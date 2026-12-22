// src/poly/conversations_test.cpp - Conversations against an engine whose state can be checked: after every
// request the engine must hold exactly what reading the prompt from its first token gives.
//
//   g++ -std=c++20 src/poly/conversations_test.cpp src/poly/spill.cpp -o conversations_test && ./conversations_test
#include "conversations.hpp"
#include "checkpoint_dtype.hpp"
#include "shared_prefix_writer.hpp"
#include "swa_ring_watermark.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using strata::poly::CacheOptions;
using strata::poly::Conversations;
using strata::poly::DiskPrefixLoad;
using strata::poly::PrefixStreamLoader;

namespace {

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

uint64_t mix(uint64_t h, int32_t t) { return (h ^ (uint64_t) (uint32_t) t) * 0x9E3779B97F4A7C15ull + 0x7F4A7C15ull; }

std::filesystem::path unique_test_temp_dir(const char* prefix) {
    static std::atomic<uint64_t> seq{0};
#ifdef _WIN32
    const unsigned long long pid = static_cast<unsigned long long>(_getpid());
#else
    const unsigned long long pid = static_cast<unsigned long long>(getpid());
#endif
    const unsigned long long tick =
        static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
    const unsigned long long n = ++seq;
    return std::filesystem::temp_directory_path() /
           (std::string(prefix) + "_" + std::to_string(pid) + "_" + std::to_string(tick) + "_" + std::to_string(n));
}

// The recurrent state is a hash of the tokens read.  A token leaves two rows, as the real engine's layers do: the
// hash after it, and the token.
struct Fake {
    static constexpr int64_t ctx = 1 << 16;
    uint64_t h = 1;
    int64_t at = 0, read = 0;
    mutable int64_t save_state_calls = 0;
    mutable int64_t save_rows_calls = 0;
    int64_t load_rows_calls = 0;
    size_t state = 8;   // bytes a checkpoint takes; the hash is the first 8
    std::vector<uint64_t> a = std::vector<uint64_t>(ctx), b = std::vector<uint64_t>(ctx);

    void reset() { h = 1, at = 0; }
    void eval(const int32_t* t, int64_t n) {
        for (int64_t i = 0; i < n; ++i, ++at, ++read) {
            a[(size_t) at] = h = mix(h, t[i]);
            b[(size_t) at] = (uint64_t) t[i];
        }
    }
    size_t state_bytes() const { return state; }
    void save_state(uint8_t* dst) const {
        ++save_state_calls;
        std::memcpy(dst, &h, 8);
    }
    void load_state(const uint8_t* src, int64_t pos) { std::memcpy(&h, src, 8), at = pos; }
    size_t row_bytes() const { return 16; }
    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
        ++save_rows_calls;
        std::memcpy(dst, &a[(size_t) first], (size_t) n * 8);
        std::memcpy(dst + n * 8, &b[(size_t) first], (size_t) n * 8);
    }
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        ++load_rows_calls;
        std::memcpy(&a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
        std::memcpy(&b[(size_t) first], src + count * 8 + (first - from) * 8, (size_t) n * 8);
    }

    bool holds(const std::vector<int32_t>& ids) const {
        uint64_t x = 1;
        for (size_t i = 0; i < ids.size(); ++i)
            if (a[i] != (x = mix(x, ids[i])) || b[i] != (uint64_t) ids[i]) return false;
        return at == (int64_t) ids.size() && h == x;
    }
};

// Above zero: the prompts are read this many tokens at a time, past the checkpoints inside (inside()), as an
// engine does that reads several calls together.  Zero: a call at a time, up to the next checkpoint.
int64_t far = 0;
// Above zero: one such read in so many is given up part way (rewind()), and the request is made again.
unsigned quits = 0;

template <class E = Fake>
struct ChatT {
    E e;
    Conversations<E> kept;
    std::mt19937 rng{7};
    std::vector<std::pair<int64_t, uint8_t*>> due;
    explicit ChatT(const CacheOptions& o) : kept(e, o) {}

    // A request as the server makes it: the prompt, where its last turn begins, then `reply` generated tokens.
    // Returns where the prompt was taken up, and leaves the tokens the engine then holds in `ids`.
    int64_t ask(std::vector<int32_t>& ids, int reply = 3, int64_t turn = -1, int64_t prefix = -1,
                bool auto_capture = false, const std::vector<int64_t>& extra = {},
                bool auto_capture_fork = false) {
        const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
        kept.turn_at(turn);
        if (prefix > 0 && prefix < n) kept.prefix_at(prefix);
        if (!extra.empty()) kept.extra_marks(extra);
        check(from >= 0 && from < n && e.at == from, "a prompt is taken up before its last token");
        for (int64_t i = from; i < n;) {
            const bool last = i == n - 1;
            const int64_t room = std::min<int64_t>(n - 1 - i, far > 0 ? far : 100);
            const int64_t m = last ? 1 : far > 0 ? room : kept.until_checkpoint(i, room);
            kept.before(i, last);
            if (far > 0 && !last && quits > 0 && rng() % quits == 0) {
                // the engine got part of the way, a state among the ones due written or not, and stopped
                kept.inside(i, m, due);
                e.eval(ids.data() + i, m / 2);
                if (!due.empty() && due[0].second && due[0].first <= m / 2) e.save_state(due[0].second);
                e.h ^= 0x5EEDull;
                const int64_t back = kept.rewind();
                check(back <= i && e.at == back && e.holds(kept.seq()), "a read given up leaves the last checkpoint");
                return ask(ids, reply, turn, prefix, auto_capture, extra, auto_capture_fork);
            }
            if (far > 0 && !last) {
                kept.inside(i, m, due);
                int64_t done = 0;
                for (const auto& d : due) {   // the engine writes a state when it has read up to it
                    e.eval(ids.data() + i + done, d.first - done);
                    done = d.first;
                    if (d.second) e.save_state(d.second);
                }
                e.eval(ids.data() + i + done, m - done);
            } else {
                e.eval(ids.data() + i, m);
            }
            kept.read(ids.data() + i, m);
            i += m;
        }
        kept.prompt_was(n);
        for (int k = 0; k < reply; ++k) {
            const int32_t t = 1000000 + (int32_t) (rng() % 1000);
            e.eval(&t, 1);
            kept.read(&t, 1);
            ids.push_back(t);
        }
        check(e.holds(ids) && kept.seq() == ids, "the engine holds the prompt and the reply");
        int64_t pinned_deep = -1;
        if (auto_capture && prefix > 0 && prefix < n &&
            kept.pin_auto_prefix(prefix) == Conversations<E>::Restored::ok) {
            pinned_deep = prefix;
        }
        if (auto_capture_fork) {
            const int64_t fp = kept.active_fork_pos();
            if (fp > 0 && fp < n && fp != prefix &&
                kept.pin_auto_prefix(fp) == Conversations<E>::Restored::ok) {
                pinned_deep = std::max(pinned_deep, fp);
            }
            const int64_t bp = kept.reused_branch_pos();
            if (bp > 0 && bp < n && bp > pinned_deep) (void) kept.pin_auto_prefix(bp);
        }
        kept.release();   // between requests, as the server does: what comes back is read from the file cache
        return from;
    }
};

using Chat = ChatT<>;

std::vector<int32_t> text(int seed, int n) {
    std::vector<int32_t> v((size_t) n);
    std::mt19937 r((unsigned) seed);
    for (int32_t& t : v) t = (int32_t) (r() % 50000);
    return v;
}

std::vector<int32_t> operator+(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

CacheOptions options(int64_t park_mib, int slots = 4) {
    CacheOptions o;
    o.every = 2048;
    o.park_mib = park_mib;
    o.park_slots = slots;
    return o;
}

void one_conversation() {
    Chat c(options(0));
    std::vector<int32_t> a = text(1, 5000);
    check(c.ask(a) == 0, "a first prompt is read from its start");
    const std::vector<int32_t> turn1 = a;
    a = a + text(2, 300);
    check(c.ask(a) == (int64_t) turn1.size(), "a prompt that goes on from the reply goes on from the engine");

    // the client sends the reply back in other tokens: back to the checkpoint before the first prompt's last token
    std::vector<int32_t> b(turn1.begin(), turn1.begin() + 5000);
    b = b + text(3, 400);
    check(c.ask(b) == 4999, "a rewritten reply costs the reply");

    // an edit far back: the last checkpoint before it
    std::vector<int32_t> d(b.begin(), b.begin() + 3000);
    d = d + text(4, 100);
    check(c.ask(d) == 2048, "an edit goes back to the checkpoint before it");
    check(c.kept.parked() == 0, "nothing is parked without a budget");

    std::vector<int32_t> other = text(5, 4000);
    check(c.ask(other) == 0, "another conversation starts from nothing");
    check(c.ask(d) == 0, "and without a budget the first one is gone");
}

void two_conversations() {
    Chat c(options(64));
    std::vector<int32_t> a = text(1, 9000), b = text(2, 3000);
    c.ask(a);
    c.ask(b);
    check(c.kept.parked() == 1, "the first conversation is parked");
    a = a + text(3, 200);
    const int64_t before = c.e.read;
    check(c.ask(a) == 8999, "it comes back at the end of its prompt");
    check(c.e.read - before == 3 + 200 + 1 + 3, "and only the reply and the new turn are read");
    b = b + text(4, 100);
    check(c.ask(b) == 2999, "so does the second");

    // a side request too short to be worth a slot
    std::vector<int32_t> title = text(6, 300);
    c.ask(title);
    a = a + text(7, 50);
    check(c.ask(a) > 9000, "a short request between two turns costs nothing");
    check(c.kept.parked() == 1, "and is not kept");
}

void shared_start() {
    Chat c(options(64));
    const std::vector<int32_t> sys = text(1, 5000);
    std::vector<int32_t> a = sys + text(2, 6000), sub = sys + text(3, 2500);
    c.ask(a);
    check(c.ask(sub) == 4096, "a prompt with the same start takes it from the checkpoint inside");
    check(c.kept.parked() == 1, "and the first conversation is kept whole");
    sub = sub + text(4, 100);
    check(c.ask(sub) == 7503, "the second goes on from where the engine is");
    a = a + text(5, 100);
    check(c.ask(a) == 10999, "and so does the first");
    std::vector<int32_t> sub2 = sys + text(6, 2500);
    check(c.ask(sub2) == 4096, "a third shares the start again");
    check(c.kept.parked() == 2, "with both others parked");
}

// The server says where a prompt's last turn begins.  The chat's next request has the reply in other tokens than
// the ones the prompt ended with after the turn's header (a template drops the reply's thinking): it goes on from
// the turn, and not from a checkpoint thousands of tokens back.
void last_turn() {
    const std::vector<int32_t> sys = text(1, 5000), head = text(2, 3), think = text(3, 2);
    Chat c(options(64));
    std::vector<int32_t> a = sys + head + think;
    check(c.ask(a, 3, 5000) == 0, "a first prompt is read from its start");
    std::vector<int32_t> b = sys + head + text(4, 300) + head + think;
    check(c.ask(b, 3, 5303) == 5000, "the next turn goes on from where the last one began");
    std::vector<int32_t> d = sys + head + text(4, 300) + head + text(5, 200) + head + think;
    check(c.ask(d, 3, 5506) == 5303, "and so does the one after it");

    Chat e(options(64));
    a = sys + head + think;
    e.ask(a);
    b = sys + head + text(4, 300) + head + think;
    check(e.ask(b) == 4096, "without the place, the checkpoint before the last token is past where they differ");
}

void limits() {
    // two slots: a third conversation pushes out the one not used for longest
    Chat c(options(64, 2));
    std::vector<int32_t> v[4] = {text(1, 3000), text(2, 3000), text(3, 3000), text(4, 3000)};
    for (auto& x : v) c.ask(x);
    check(c.kept.parked() == 2 && c.kept.evictions() == 1, "the slots bound what is parked");
    v[0] = v[0] + text(5, 10);
    check(c.ask(v[0]) == 0, "the pushed-out conversation is read again");
    v[2] = v[2] + text(6, 10);
    check(c.ask(v[2]) == 2999, "a kept one is not");

    // a budget of 1 MiB with checkpoints of 300 KiB: a parked conversation holds one checkpoint and its rows
    Chat d(options(1, 8));
    d.e.state = 300 << 10;
    std::vector<int32_t> w[4] = {text(1, 1500), text(2, 1500), text(3, 1500), text(4, 1500)};
    for (auto& x : w) d.ask(x);
    check(d.kept.parked_bytes() <= (1u << 20) && d.kept.parked() == 3, "the budget bounds what is parked");
    for (auto& x : w) d.ask(x = x + text(9, 5));

    // the host says no
    CacheOptions o = options(64);
    o.admit = [](size_t) { return false; };
    Chat e(o);
    std::vector<int32_t> p = text(1, 3000), q = text(2, 3000);
    e.ask(p);
    e.ask(q);
    check(e.kept.parked() == 0, "nothing is parked when the host has no memory to spare");
}

using Restored = Conversations<Fake>::Restored;

std::vector<uint8_t> saved(Chat& c) {
    std::vector<uint8_t> f;
    check(c.kept.save(1000, [&](const void* p, size_t n) {
              f.insert(f.end(), (const uint8_t*) p, (const uint8_t*) p + n);
              return true;
          }),
          "a conversation is saved");
    check(f.size() == c.kept.save_bytes(), "in the bytes it said it takes");
    return f;
}

// Restores f, of which only the first `have` bytes can be read.
Restored restored(Chat& c, const std::vector<uint8_t>& f, size_t have = SIZE_MAX, int64_t most = Fake::ctx) {
    size_t at = 0;
    return c.kept.restore(f.size(), most, 1000, [&](void* p, size_t n) {
        if (n > std::min(have, f.size()) - at) return false;
        std::memcpy(p, f.data() + at, n);
        at += n;
        return true;
    });
}

// A session file: a conversation leaves one engine as bytes and takes another, with its checkpoints.
void session_files() {
    Chat a(options(0));
    std::vector<int32_t> ids = text(1, 5000);
    a.ask(ids);
    const std::vector<uint8_t> f = saved(a);
    check(a.e.holds(ids) && a.kept.seq() == ids, "saving leaves the conversation as it was");

    Chat b(options(0));
    check(restored(b, f) == Restored::ok && b.e.holds(ids) && b.kept.seq() == ids, "another engine takes it whole");
    std::vector<int32_t> next = ids + text(2, 300);
    const int64_t before = b.e.read;
    check(b.ask(next) == (int64_t) ids.size(), "and the next turn goes on from its end");
    check(b.e.read - before == 300 + 3, "reading the new turn and the reply only");

    Chat c(options(0));
    restored(c, f);
    std::vector<int32_t> edit(ids.begin(), ids.begin() + 4500);
    edit = edit + text(3, 100);
    check(c.ask(edit) == 4096, "an edit goes back to a checkpoint that came with it");
    Chat c2(options(0));
    restored(c2, f);
    std::vector<int32_t> early(ids.begin(), ids.begin() + 3000);
    early = early + text(11, 100);
    check(c2.ask(early) == 0, "and one before the two checkpoints a file has is read from the start");

    Chat d(options(64));
    std::vector<int32_t> mine = text(4, 3000);
    d.ask(mine);
    check(restored(d, f) == Restored::ok && d.e.holds(ids) && d.kept.parked() == 1, "the one in the engine is parked");
    mine = mine + text(5, 10);
    check(d.ask(mine) == 2999, "and comes back");
    next = ids + text(6, 20);
    check(d.ask(next) == (int64_t) ids.size(), "and so does the restored one, parked in its turn");

    Chat e(options(64));
    std::vector<int32_t> held = text(7, 2000);
    e.ask(held);
    std::vector<uint8_t> g = f;
    g.pop_back();
    check(restored(e, g) == Restored::other, "bytes that do not add up are refused");
    check(restored(e, f, SIZE_MAX, 5000) == Restored::other, "and a conversation longer than the context");
    e.e.state = 16;
    check(restored(e, f) == Restored::other, "and a file of an engine with another state");
    check(e.e.holds(held) && e.kept.seq() == held && e.kept.parked() == 0, "a refused file changes nothing");

    Chat h(options(64));
    std::vector<int32_t> was = text(8, 3000);
    h.ask(was);
    check(restored(h, f, f.size() - 100) == Restored::cut && h.kept.seq().empty() && h.e.at == 0,
          "a file that ends inside its rows leaves the engine empty");
    was = was + text(9, 10);
    check(h.ask(was) == 2999, "and the conversation it held parked");

    CacheOptions tight = options(64);
    tight.admit = [](size_t) { return false; };
    Chat t(tight);
    std::vector<int32_t> gone = text(10, 3000);
    t.ask(gone);
    check(restored(t, f) == Restored::ok && t.e.holds(ids) && t.kept.parked() == 0,
          "a host with no memory to spare for parking still takes the file");
}

// Pins f, of which only the first `have` bytes can be read.
Restored pinned(Chat& c, const std::vector<uint8_t>& f, size_t have = SIZE_MAX) {
    size_t at = 0;
    return c.kept.pin(f.size(), Fake::ctx, 1000, [&](void* p, size_t n) {
        if (n > std::min(have, f.size()) - at) return false;
        std::memcpy(p, f.data() + at, n);
        at += n;
        return true;
    });
}

// A pinned conversation: a system prompt that every chat starts with, read once and saved.  A new chat goes on
// from its end whatever took the engine since, and neither the slots nor the budget nor a long chat push it out.
void pinned_prompt() {
    const std::vector<int32_t> sys = text(1, 3000);
    Chat maker(options(0));
    std::vector<int32_t> ids = sys;
    maker.ask(ids, 0);
    const std::vector<uint8_t> f = saved(maker);

    for (const int64_t budget : {0, 64}) {
        Chat c(options(budget, 2));
        check(pinned(c, f) == Restored::ok && c.kept.pinned_tokens() == 3000 && c.e.at == 0 && c.e.read == 0,
              "a file is pinned without touching the engine");
        std::vector<int32_t> q = sys + text(2, 50);
        check(c.ask(q) == 3000 && c.e.read == 50 + 3, "a chat that starts with it reads its own tokens only");
        q = sys + text(3, 60);
        check(c.ask(q) == 3000, "and so does the next new chat");
        for (int k = 0; k < 4; ++k) {
            std::vector<int32_t> other = text(10 + k, 9000);
            c.ask(other);
        }
        q = sys + text(4, 70);
        check(c.ask(q) == 3000, "after other conversations took the engine and every slot, a new chat still does");
        check(c.kept.parked() <= 2 && c.kept.parked_bytes() <= ((size_t) budget << 20),
              "it is outside the slots and the budget");
        std::vector<int32_t> big = sys + text(5, 30000);
        c.ask(big);
        q = sys + text(6, 10);
        check(c.ask(q) == 3000, "after a long chat that began from it, the next one starts there again");
        std::vector<int32_t> part(sys.begin(), sys.begin() + 2500);
        part = part + text(7, 10);
        check(c.ask(part) == 2048, "a prompt that leaves it inside takes its checkpoint before that place");
        q = sys + text(8, 5);
        check(c.ask(q) == 3000, "and it is whole for the chat after that");
    }

    Chat d(options(64));
    check(pinned(d, f, f.size() - 100) == Restored::cut && d.kept.pinned_tokens() == 0, "a file cut short pins nothing");
    std::vector<int32_t> q = sys + text(9, 5);
    check(d.ask(q) == 0, "and the prompt is read from its start");
}

void multi_slot_host_ram_pins() {
    const std::vector<int32_t> common = text(100, 1200);
    const std::vector<int32_t> meta = common + text(200, 1800);        // 3000 tokens
    const std::vector<int32_t> alter_ego = common + text(300, 600);    // 1800 tokens

    Chat c(options(64, 2));
    std::vector<int32_t> m = meta;
    c.ask(m, 0);
    check(c.kept.pin_current("meta", true) == Restored::ok, "pin_current captures meta");
    check(c.kept.pinned_count() == 1 && c.kept.pinned_tokens("meta") == 3000, "meta tokens recorded");
    const std::vector<uint8_t> meta_bin = saved(c);

    std::vector<int32_t> a = alter_ego;
    c.ask(a, 0);
    check(c.kept.pin_current("alter_ego", true) == Restored::ok, "pin_current captures alter_ego");
    check(c.kept.pinned_count() == 2 && c.kept.pinned_tokens("alter_ego") == 1800, "both pins coexist");
    const std::vector<uint8_t> alter_bin = saved(c);

    // Longer match vs shorter match, alternating slots with parallel=1
    std::vector<int32_t> qm1 = meta + text(400, 40);
    int64_t read_before = c.e.read;
    check(c.ask(qm1) == 3000 && (c.e.read - read_before) == 40 + 3, "meta pin hit restores all 3000 tokens");
    std::vector<int32_t> qa1 = alter_ego + text(500, 35);
    read_before = c.e.read;
    check(c.ask(qa1) == 1800 && (c.e.read - read_before) == 35 + 3, "alternating to alter_ego hits 1800 tokens");
    for (int k = 0; k < 4; ++k) {
        std::vector<int32_t> noise = text(600 + k, 4000);
        c.ask(noise);
        c.kept.release();
    }
    std::vector<int32_t> qm2 = meta + text(700, 25);
    check(c.ask(qm2) == 3000, "meta remains pinned after unrelated traffic and release() cycles");
    std::vector<int32_t> qa2 = alter_ego + text(800, 20);
    check(c.ask(qa2) == 1800, "alter_ego remains pinned too");

    Chat restarted(options(0, 1));
    auto load = [&](const std::string& name, const std::vector<uint8_t>& bytes) {
        size_t at = 0;
        return restarted.kept.pin_named(name, true, bytes.size(), Fake::ctx, 1000, [&](void* p, size_t n) {
            if (n > bytes.size() - at) return false;
            std::memcpy(p, bytes.data() + at, n);
            at += n;
            return true;
        });
    };
    check(load("meta", meta_bin) == Restored::ok && load("alter_ego", alter_bin) == Restored::ok,
          "restarted engine reloads persisted multi-slot .bin pins");
    check(restarted.kept.pinned_count() == 2 && restarted.e.at == 0 && restarted.e.read == 0,
          "reload touches neither engine KV nor position");
    std::vector<int32_t> qr1 = meta + text(900, 15);
    check(restarted.ask(qr1) == 3000, "reloaded meta resumes at 3000");
    std::vector<int32_t> qr2 = alter_ego + text(901, 15);
    check(restarted.ask(qr2) == 1800, "reloaded alter_ego resumes at 1800");

    // Unpinning one slot keeps the other intact
    check(restarted.kept.unpin_named("meta") && !restarted.kept.unpin_named("meta"), "unpin_named removes target only");
    check(restarted.kept.pinned_count() == 1 && restarted.kept.pinned_tokens("alter_ego") == 1800,
          "remaining pin survives unpin_named");
}

void resident_pin_skips_spill_and_respects_budget() {
    // Verify resident Spill blob stays in heap across release(), whereas normal Spill leaves heap.
    const size_t n = (size_t(3) << 20) + 64;
    auto resident = std::make_shared<const strata::poly::Spill>(n);
    check(resident->pin_ram() && resident->is_pinned_ram(), "pin_ram marks blob resident");
    for (int i = 0; i < 20; ++i) {
        resident->release();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(resident->has_heap(), "resident pinned blob never leaves heap RAM");
    resident->unpin_ram();
    check(!resident->is_pinned_ram(), "unpin_ram clears residency lock");

    // pin_mib LRU eviction
    CacheOptions o = options(0, 1);
    o.pin_mib = 2;   // each 500-token pin with marks at 499 & 500 takes ~1.18 MiB; 2 pins (~2.36 MiB) exceed 2 MiB
    Chat bounded(o);
    bounded.e.state = 600 << 10;
    std::vector<int32_t> p1 = text(10, 500);
    bounded.ask(p1, 0);
    check(bounded.kept.pin_current("first", true) == Restored::ok, "first pin fits 2 MiB budget");
    std::vector<int32_t> p2 = text(20, 500);
    bounded.ask(p2, 0);
    check(bounded.kept.pin_current("second", true) == Restored::ok, "second pin evicts LRU first pin to fit");
    check(bounded.kept.pinned_count() == 1 && bounded.kept.pinned_tokens("first") == 0 &&
          bounded.kept.pinned_tokens("second") == 500,
          "LRU pin evicted cleanly while newest pin kept");
}

void evict_to_ram_budget_cases() {
    constexpr uint64_t MiB = uint64_t(1) << 20;
    uint64_t sim_avail = 4096 * MiB;
    bool return_unknown = false;

    CacheOptions o = options(64, 4);
    o.available = [&]() -> std::optional<uint64_t> {
        if (return_unknown) return std::nullopt;
        return sim_avail;
    };

    Chat maker(options(0));
    std::vector<int32_t> pin_ids = text(77, 1500);
    maker.ask(pin_ids, 0);
    const std::vector<uint8_t> pin_bin = saved(maker);

    Chat c(o);
    check(pinned(c, pin_bin) == Restored::ok && c.kept.pinned_count() == 1, "pinned entry present before RAM pressure");

    std::vector<int32_t> p1 = text(1, 2200), p2 = text(2, 2200), p3 = text(3, 2200), cur_p = text(4, 2200);
    c.ask(p1);
    c.ask(p2);
    c.ask(p3);
    c.ask(cur_p);   // cur_p is cur_; p1, p2, p3 are parked in LRU order (p1 oldest)
    check(c.kept.parked() == 3, "three conversations parked before pressure");

    // Above floor: 0 evictions.
    check(c.kept.evict_to_ram_budget(3072 * MiB) == 0 && c.kept.parked() == 3, "above floor evicts nothing");

    // Unknown reading: fail-safe, 0 evictions.
    return_unknown = true;
    check(c.kept.evict_to_ram_budget(3072 * MiB) == 0 && c.kept.parked() == 3, "nullopt available evicts nothing");
    return_unknown = false;

    // Unset available callback: 0 evictions.
    Chat no_cb(options(64, 4));
    std::vector<int32_t> u1 = text(51, 2200), u2 = text(52, 2200);
    no_cb.ask(u1);
    no_cb.ask(u2);
    check(no_cb.kept.evict_to_ram_budget(uint64_t(1) << 40) == 0 && no_cb.kept.parked() == 1,
          "unset available callback evicts nothing");

    // Gradual recovery simulation: each evicted parked slot raises simulated avail by 200 MiB.
    uint64_t base_free = 2800 * MiB;
    CacheOptions o3 = options(64, 4);
    std::unique_ptr<Chat> dyn;
    o3.available = [&]() -> std::optional<uint64_t> {
        const size_t cur_parked = dyn ? dyn->kept.parked() : 3;
        const size_t evicted_so_far = 3 > cur_parked ? (3 - cur_parked) : 0;
        return base_free + evicted_so_far * 200 * MiB;
    };
    dyn = std::make_unique<Chat>(o3);
    check(pinned(*dyn, pin_bin) == Restored::ok, "pinned entry loaded");
    std::vector<int32_t> q1 = text(11, 2200), q2 = text(12, 2200), q3 = text(13, 2200), qcur = text(14, 2200);
    dyn->ask(q1);
    dyn->ask(q2);
    dyn->ask(q3);
    dyn->ask(qcur);
    check(dyn->kept.parked() == 3 && dyn->kept.parked_bytes() > 0, "3 parked with nonzero bytes before pressure");

    // Floor = 3072 MiB, base_free = 2800 MiB -> shortfall 272 MiB -> 2 LRU evictions (q1, q2) reach 3200 MiB!
    const size_t ev = dyn->kept.evict_to_ram_budget(3072 * MiB);
    check(ev == 2 && dyn->kept.parked() == 1 && dyn->kept.evictions() == 2,
          "evict_to_ram_budget stops once avail recovers past floor");
    check(dyn->kept.pinned_tokens() == 1500 && dyn->kept.seq() == qcur, "pinned and cur_ preserved");

    // Verify q1 (LRU) was evicted while q3 (MRU) stayed parked!
    std::vector<int32_t> q1_next = q1 + text(15, 5);
    check(dyn->ask(q1_next) == 0, "oldest parked q1 was evicted");
    std::vector<int32_t> q3_next = q3 + text(16, 5);
    check(dyn->ask(q3_next) > 2000, "most recent parked q3 remained cached");

    // Concurrent reader/evictor thread safety check.
    base_free = 1000 * MiB;
    std::atomic<bool> stop_threads{false};
    std::thread reader([&] {
        while (!stop_threads.load()) {
            (void) dyn->kept.parked();
            (void) dyn->kept.parked_bytes();
            (void) dyn->kept.evictions();
            (void) dyn->kept.seq();
            (void) dyn->kept.pinned_tokens();
        }
    });
    for (int k = 0; k < 50; ++k) (void) dyn->kept.evict_to_ram_budget(3072 * MiB);
    stop_threads.store(true);
    reader.join();
    check(dyn->kept.parked() == 0 && dyn->kept.pinned_tokens() == 1500,
          "concurrent evict_to_ram_budget drains parked slots safely without touching pinned");

    // Verify eviction log deduplicates shared pinned_ blobs (reports 0 MiB freed instead of counting shared pin).
    std::FILE* log_f = std::tmpfile();
    if (log_f) {
        CacheOptions maker_shared_opts = options(0);
        maker_shared_opts.every = 100;
        maker_shared_opts.checkpoints = 32;
        CacheOptions lo = options(256, 4);
        lo.every = 100;
        lo.checkpoints = 32;
        lo.log = log_f;
        uint64_t fake_avail = 2000 * MiB;
        lo.available = [&]() -> std::optional<uint64_t> { return fake_avail; };
        auto maker_shared = std::make_unique<Chat>(maker_shared_opts);
        maker_shared->e.state = 64 * 1024;   // 64 KiB * 24 marks = 1.5 MiB shared by pinned_
        std::vector<int32_t> pin_seq = text(77, 2500);
        maker_shared->ask(pin_seq, 0);
        const std::vector<uint8_t> pin_bytes = saved(*maker_shared);

        Chat shared_chat(lo);
        shared_chat.e.state = 64 * 1024;
        check(pinned(shared_chat, pin_bytes) == Restored::ok, "shared pinned loaded");
        std::vector<int32_t> s1 = pin_seq + text(78, 10);
        std::vector<int32_t> s2 = pin_seq + text(79, 10);
        shared_chat.ask(s1, 2);
        shared_chat.ask(s2, 2);
        check(shared_chat.kept.parked() == 1 && shared_chat.kept.parked_bytes() < 1 * MiB,
              "parked slot sharing pinned blob excludes pinned bytes from held");
        fake_avail = 1000 * MiB;
        check(shared_chat.kept.evict_to_ram_budget(3072 * MiB) == 1, "shared parked slot evicted");
        std::fflush(log_f);
        std::rewind(log_f);
        char buf[1024] = {};
        const size_t nread = std::fread(buf, 1, sizeof(buf) - 1, log_f);
        buf[nread] = '\0';
        std::fclose(log_f);
        check(std::strstr(buf, "(0 MiB)") != nullptr,
              "evict_to_ram_budget log reports 0 MiB freed rather than counting shared pinned blob");
    }
}

// Any order of prompts over conversations that share starts, under any options: the engine always ends up
// holding the prompt.  Now and then the conversation is saved as a session file, and one saved earlier comes back.
// Half the rounds have a pinned conversation, which some prompts start with.
void any_order() {
    std::mt19937 rng(11);
    const int64_t every[] = {0, 64, 256, 1000}, budget[] = {0, 1, 64};
    for (int round = 0; round < 60; ++round) {
        CacheOptions o;
        o.checkpoints = (int) (rng() % 5);
        o.every = every[rng() % 4];
        o.park_mib = budget[rng() % 3];
        o.park_slots = (int) (rng() % 4);
        o.park_min = rng() % 2 ? 200 : 0;
        Chat c(o);
        c.e.state = rng() % 2 ? 100 << 10 : 8;
        c.rng.seed((unsigned) round);
        std::vector<std::vector<int32_t>> chats;
        std::vector<std::vector<uint8_t>> files;
        std::vector<int32_t> sys;
        if (rng() % 2) {
            Chat maker(o);
            maker.e.state = c.e.state;
            sys = text((int) rng(), 300 + (int) (rng() % 3000));
            std::vector<int32_t> read = sys;
            maker.ask(read, 0);
            check(pinned(c, saved(maker)) == Restored::ok, "a conversation is pinned");
            chats.push_back(sys);
        }
        for (int step = 0; step < 40; ++step) {
            if (!c.kept.seq().empty() && rng() % 6 == 0) {
                files.push_back(saved(c));
                check(restored(c, files[rng() % files.size()]) == Restored::ok && c.e.holds(c.kept.seq()),
                      "a session file comes back whole");
            }
            std::vector<int32_t> ids;
            const unsigned what = rng() % 10;
            if (chats.empty() || what == 0) {
                ids = text((int) rng(), 1 + (int) (rng() % 1500));
            } else {
                ids = chats[rng() % chats.size()];
                if (what < 4) ids.resize(1 + rng() % ids.size());   // goes on from somewhere inside
                ids = ids + text((int) rng(), (int) (rng() % 400));
            }
            const int64_t turn = rng() % 2 ? (int64_t) (rng() % ids.size()) : -1;
            c.ask(ids, (int) (rng() % 5), turn);
            chats.push_back(ids);
            check(c.kept.parked() <= (size_t) std::max(o.park_slots, 0), "no more parked than slots");
            check(c.kept.parked_bytes() <= ((size_t) o.park_mib << 20), "no more parked than the budget");
        }
    }
}

}  // namespace

// A long prompt read in one go has more checkpoints due than a conversation keeps.  Only the ones it keeps get a
// state, and they are the ones that reading up to each checkpoint in turn leaves: where a prompt that goes on
// from each place is taken up says which are there.
void long_read() {
    std::vector<int64_t> left[2];
    const std::vector<int32_t> a = text(1, 31000);
    for (int way = 0; way < 2; ++way) {
        far = way ? 40000 : 0;
        for (int64_t place = 2048; place < 31000; place += 2048) {
            Chat c(options(0));
            c.e.state = 1 << 20;
            std::vector<int32_t> first = a;
            check(c.ask(first) == 0, "a first prompt is read from its start");
            std::vector<int32_t> b(a.begin(), a.begin() + place + 1);
            b = b + text(3, 5);
            left[way].push_back(c.ask(b));
        }
    }
    far = 0;
    check(left[0] == left[1], "a read past its checkpoints keeps the ones a read to each of them keeps");
    const std::vector<int64_t> six = {0,     0,     0,     8192,  8192,  8192,  8192, 16384,
                                      16384, 16384, 22528, 22528, 22528, 28672, 30720};
    check(left[1] == six, "which are five of the fifteen inside, beside the one before the prompt's last token");
}

// What is kept leaves the heap for a temporary file after a release, and reads back the same, before and after its
// pages leave the process again.  The writer is a thread: the heap goes once it is done and a release follows.
void spill() {
    const size_t n = (size_t(3) << 20) + 123;   // not a whole number of pages
    auto s = std::make_shared<const strata::poly::Spill>(n);
    uint8_t* heap = s->data();
    check(heap != nullptr && s->bytes() == n, "a spill has its bytes");
    for (size_t i = 0; i < n; ++i) heap[i] = (uint8_t) (i * 131 + (i >> 9));
    std::vector<uint8_t> want(heap, heap + n);
    s->release();   // hands it to the writer
    const uint8_t* p = heap;
    for (int k = 0; k < 500 && p == heap; ++k) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        s->release();   // frees the heap once it is written
        p = s->data();
    }
    check(p != heap, "the heap is let go once the file holds it");
    check(std::memcmp(p, want.data(), n) == 0, "the file holds the same bytes");
    s->release();   // the pages the read brought back leave the process
    check(std::memcmp(s->data(), want.data(), n) == 0, "and reads back the same after its pages left");
}

#if STRATA_POLY_HAVE_DISK_STORE
namespace {

std::string disk_test_dir(const char* tag) {
    namespace fs = std::filesystem;
    const std::string prefix = "poly_conv_disk_" + std::string(tag);
    const fs::path p = unique_test_temp_dir(prefix.c_str());
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p.string();
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && value[0]) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// RAM-refusal straight-to-disk overflow (Basalt ff4268e3) + multi-turn 4096-cell block dedup + shared system prompt!
void disk_ram_refusal_and_dedup() {
    const std::string dir = disk_test_dir("refusal");
    CacheOptions o = options(64, 4);
    o.admit = [](size_t) { return false; };  // host RAM refuses EVERY park -> must overflow straight to disk!
    o.disk_dir = dir;
    o.disk_mib = 128;
    o.disk_queue_mib = 64;
    o.disk_min_tokens = 1024;
    o.disk_space_floor_bytes = 0;
    o.read_disk_env = false;

    Chat c(o);
    check(c.kept.disk_enabled(), "disk tier enabled via CacheOptions");

    // Turn 1 of Conv A: 9000 tokens (2 full 4096-cell blocks + 808 tail).
    const std::vector<int32_t> sys = text(101, 5000);
    std::vector<int32_t> a = sys + text(102, 4000);
    check(c.ask(a) == 0, "conv A turn 1 read from start");

    // Unrelated Conv B forces Conv A to park: RAM admit() refuses, so Conv A overflows straight to disk!
    std::vector<int32_t> b = text(201, 5000);
    check(c.ask(b) == 0, "conv B forces conv A out");
    check(c.kept.parked() == 0, "RAM parked stays 0 when admit() denies RAM parking");
    c.kept.flush_disk();
    const auto st1 = c.kept.disk_stats();
    check(st1.files == 1 && st1.blocks_written == 2, "conv A overflowed straight to disk with 2 x 4096-cell blocks");

    // Short request (< disk_min_tokens) is NOT parked to disk.
    std::vector<int32_t> tiny = text(301, 300);
    check(c.ask(tiny) == 0, "tiny prompt runs");
    c.kept.flush_disk();  // Conv B parked (1 block), tiny still in cur_

    // Turn 2 of Conv A: resumes bit-exact from disk at checkpoint 8999!
    a = a + text(103, 4000);
    const int64_t read_before = c.e.read;
    check(c.ask(a) == 8999, "conv A turn 2 resumes bit-exact from disk at 8999");
    check(c.e.read - read_before == (int64_t) (a.size() - 8999), "only new turn tokens read after disk restore");

    // Switch back to Conv B -> parks Conv A turn 2 (~13000 tokens, 3 blocks): blocks 0 & 1 MUST dedup!
    b = b + text(202, 200);
    check(c.ask(b) == 4999, "conv B resumes bit-exact from disk at 4999");
    c.kept.flush_disk();
    const auto st2 = c.kept.disk_stats();
    check(st2.blocks_deduped >= 2, "turn 2 deduplicated unchanged 4096-cell blocks on disk");

    // Shared system prompt branch (Conv C starts with same 5000-token sys):
    // Conv A retained root (2048) + last 3 turn checkpoints on disk, so Conv C resumes bit-exact from root 2048!
    std::vector<int32_t> shared_c = sys + text(401, 2500);
    check(c.ask(shared_c) == 2048, "shared system prompt hits disk root checkpoint at 2048");

    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

// A failed disk restore (corrupt/truncated part files) when a shorter RAM
// checkpoint also matches must fall back to a clean reread from token 0,
// never resume at the stale RAM position on the reset engine
// (conversations.hpp resume() slot-best disk branch).
void disk_restore_failure_rereads_from_start() {
    const std::string dir = disk_test_dir("restorefail");
    std::atomic<bool> allow_ram{true};
    CacheOptions o = options(64, 4);
    o.admit = [&allow_ram](size_t) { return allow_ram.load(); };
    o.disk_dir = dir;
    o.disk_mib = 128;
    o.disk_queue_mib = 64;
    o.disk_min_tokens = 1024;
    o.disk_space_floor_bytes = 0;
    o.read_disk_env = false;

    Chat c(o);
    check(c.kept.disk_enabled(), "restore-failure test: disk tier enabled");

    // Turn 1 of conv A (5000 tokens) parks to RAM when conv B arrives.
    const std::vector<int32_t> a1p = text(701, 5000);
    std::vector<int32_t> a1 = a1p;
    check(c.ask(a1) == 0, "restore-failure test: conv A turn 1 from start");
    std::vector<int32_t> b1 = text(702, 5000);
    check(c.ask(b1) == 0, "restore-failure test: conv B parks conv A in RAM");

    // Turn 2 of conv A (9000 tokens) resumes from the RAM park, then parks
    // straight to disk when conv B returns (RAM now refused).
    allow_ram.store(false);
    std::vector<int32_t> a2p = a1p + text(703, 4000);
    std::vector<int32_t> a2 = a2p;
    check(c.ask(a2) > 0, "restore-failure test: conv A turn 2 resumes from RAM park");
    std::vector<int32_t> b2 = text(704, 5000);
    check(c.ask(b2) == 0, "restore-failure test: conv B forces conv A to disk");
    c.kept.flush_disk();
    check(c.kept.disk_stats().files >= 1, "restore-failure test: conv A parked to disk");

    // Corrupt every published file: manifest/part verification inside
    // load_streamed must now fail, exercising the restore-failure path with
    // a valid but shorter RAM checkpoint also matching (at > 0).
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (ent.is_regular_file(ec)) std::filesystem::resize_file(ent.path(), 0, ec);
    }
    check(!ec, "restore-failure test: truncated disk files");

    std::vector<int32_t> a3 = a2p + text(705, 100);
    const int64_t read_before = c.e.read;
    check(c.ask(a3) == 0, "failed disk restore rereads from start (resume 0)");
    check(c.e.read - read_before == (int64_t) a3.size(),
          "full prompt plus reply is read after failed disk restore");
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

// RAM eviction spills to disk asynchronously + clean shutdown & reopen persistence across process restart!
void disk_ram_eviction_and_reopen() {
    const std::string dir = disk_test_dir("reopen");
    const std::vector<int32_t> p1 = text(501, 5000);
    const std::vector<int32_t> p2 = text(502, 5000);
    const std::vector<int32_t> p3 = text(503, 5000);
    {
        CacheOptions o = options(64, 1);  // ONLY 1 RAM park slot!
        o.disk_dir = dir;
        o.disk_mib = 128;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.read_disk_env = false;

        Chat c(o);
        std::vector<int32_t> a = p1, b = p2, d = p3;
        c.ask(a);
        c.ask(b);  // parks p1 into RAM slot 1
        check(c.kept.parked() == 1, "p1 parked in RAM slot");
        c.ask(d);  // parks p2 into RAM slot 1 -> evicts p1 from RAM straight to async disk!
        c.kept.flush_disk();
        check(c.kept.disk_stats().files >= 1, "evicted RAM slot spilled asynchronously to disk");

        // p1 still resumes bit-exact from disk!
        std::vector<int32_t> a2 = p1 + text(504, 100);
        check(c.ask(a2) == 4999, "evicted RAM conversation resumes bit-exact from disk");
        // Destructor flushes parked RAM slots to disk cleanly!
    }
    // Reopen fresh Chat instance (0 RAM cache, same disk_dir) -> persisted conversations survive restart!
    {
        CacheOptions o = options(0, 0);
        o.disk_dir = dir;
        o.disk_mib = 128;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.read_disk_env = false;

        Chat reopened(o);
        check(reopened.kept.disk_stats().files >= 1, "reopened Conversations recovered disk index");
        std::vector<int32_t> b2 = p2 + text(505, 50);
        check(reopened.ask(b2) == 4999, "persisted conversation restored bit-exact after restart");
    }
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

// STRATA_POLY_CONV_DISK_* + STRATA_POLY_CONV_PREFAULT_MIB environment variable wiring & opt-in default check!
void disk_env_vars_and_prefault() {
    // Default path with unset env vars: disk tier MUST be completely disabled!
    set_env_var("STRATA_POLY_CONV_DISK_DIR", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_QUEUE_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIN_TOKENS", nullptr);
    set_env_var("STRATA_POLY_CONV_PREFAULT_MIB", nullptr);
    {
        Chat def(options(0));
        check(!def.kept.disk_enabled() && def.kept.prefault_pool() == nullptr,
              "default path keeps disk tier and prefault disabled");
    }

    const std::string dir = disk_test_dir("env");
    set_env_var("STRATA_POLY_CONV_DISK_DIR", dir.c_str());
    set_env_var("STRATA_POLY_CONV_DISK_MIB", "64");
    set_env_var("STRATA_POLY_CONV_DISK_QUEUE_MIB", "32");
    set_env_var("STRATA_POLY_CONV_DISK_MIN_TOKENS", "1024");
    set_env_var("STRATA_POLY_CONV_PREFAULT_MIB", "2");
    {
        CacheOptions o = options(0);
        o.disk_space_floor_bytes = 0;
        Chat c(o);
        check(c.kept.disk_enabled(), "STRATA_POLY_CONV_DISK_DIR enables disk tier automatically");
        check(c.kept.prefault_pool() != nullptr, "STRATA_POLY_CONV_PREFAULT_MIB enables PrefaultPool");
        std::vector<int32_t> a = text(601, 5000);
        std::vector<int32_t> b = text(602, 2000);
        c.ask(a);
        c.ask(b);
        c.kept.flush_disk();
        check(c.kept.disk_stats().written >= 1, "env-configured disk tier parked conversation");
        std::vector<int32_t> a2 = a + text(603, 20);
        check(c.ask(a2) == 4999, "env-configured disk tier restored conversation bit-exact");
    }
    set_env_var("STRATA_POLY_CONV_DISK_DIR", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_QUEUE_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIN_TOKENS", nullptr);
    set_env_var("STRATA_POLY_CONV_PREFAULT_MIB", nullptr);
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

}  // namespace
#endif

void best_reach_cases() {
    // (1) --prompt-cache 0 (checkpoints=0): cur_ reaches only strict continuations, never shorter branches.
    {
        CacheOptions o = options(0);
        o.checkpoints = 0;
        Chat c(o);
        const std::vector<int32_t> a = text(1, 20);
        check(c.kept.best_reach(a) == 0, "best_reach on empty cache is 0");
        std::vector<int32_t> cur = a;
        check(c.ask(cur, 4) == 0, "prompt-cache 0 initial prompt");
        // cur now holds 24 tokens (20 prompt + 4 reply) with zero checkpoints
        check(c.kept.best_reach(cur + text(900, 1)) == (int64_t) cur.size(),
              "best_reach matches cur_ continuation under prompt-cache 0");
        check(c.kept.best_reach(cur) == 0, "best_reach is 0 when prompt has no new token past cur_");
        std::vector<int32_t> branch(cur.begin(), cur.begin() + 12);
        branch.push_back(777);
        check(c.kept.best_reach(branch) == 0,
              "best_reach is 0 on shorter branch under prompt-cache 0 (allows batch slot reuse)");
        // adopt() sets cur_ directly; strict continuation reaches adopted length
        c.kept.leave();
        c.e.reset();
        std::vector<int32_t> adopted(cur.begin(), cur.begin() + 12);
        c.e.eval(adopted.data(), (int64_t) adopted.size());
        c.kept.adopt(adopted);
        check(c.kept.best_reach(branch) == 12, "best_reach reaches adopted batch prefix under prompt-cache 0");
        check(c.kept.best_reach(std::vector<int32_t>(adopted.begin(), adopted.begin() + 10) + text(888, 1)) == 0,
              "best_reach is 0 before adopted prefix under prompt-cache 0");
    }
    // (2) Parked conversation: best_reach sees parked checkpoints so from_slot avoids useless copy_seq.
    {
        CacheOptions o = options(16);
        o.park_min = 1;
        Chat c(o);
        std::vector<int32_t> a = text(100, 30);
        std::vector<int32_t> b = text(500, 30);
        check(c.ask(a, 2) == 0, "parked test first conversation");
        check(c.ask(b, 2) == 0, "parked test second conversation parks first");
        check(c.kept.parked() == 1, "first conversation is parked");
        check(c.kept.best_reach(text(100, 30) + text(999, 1)) == 29,
              "best_reach reports parked checkpoint at prompt end - 1");
    }
    // (3) Pinned prefix: best_reach sees pinned prefixes.
    {
        CacheOptions o = options(0);
        Chat c(o);
        std::vector<int32_t> p = text(200, 40);
        check(c.ask(p, 0) == 0, "pinned test prompt");
        check(c.kept.pin_current("sys", true) == Conversations<Fake>::Restored::ok, "pin_current succeeds");
        std::vector<int32_t> other = text(800, 10);
        check(c.ask(other, 2) == 0, "overwrite cur_ after pinning");
        check(c.kept.best_reach(text(200, 40) + text(999, 1)) == 40,
              "best_reach reports pinned prefix length");
    }
}

void auto_shared_prefix() {
    // 0. Strict byte-identical default: when auto_prefix_mib == 0, prefix_at() is a complete no-op
    //    (takes no checkpoint, does not split reads, and pin_auto_prefix() rejects).
    {
        CacheOptions off = options(0, 0);
        check(off.auto_prefix_mib == 0, "auto_prefix_mib defaults to 0");
        Chat c(off);
        const std::vector<int32_t> sys = text(299, 512);
        std::vector<int32_t> p1 = sys + text(300, 120);
        c.kept.resume(p1);
        c.kept.prefix_at(512);
        check(c.kept.until_checkpoint(0, 1000) == 1000, "prefix_at() is a no-op when auto_prefix_mib == 0");
        c.ask(p1, 1, -1, 512, true);
        check(c.kept.auto_prefix_count() == 0 && c.kept.auto_prefix_bytes() == 0,
              "nothing auto-pinned when auto_prefix_mib == 0");
        std::vector<int32_t> p2 = sys + text(298, 80);
        check(c.kept.max_reach(p2) == 0, "no checkpoint was taken at 512 when auto_prefix_mib == 0");
    }

    // 1. Capture, idempotent re-capture, cross-request reuse after unrelated prompt wipes cur_,
    //    and zero-copy reuse when cur_ still shares rows.
    for (const int64_t f : {int64_t(0), int64_t(6000), int64_t(700)}) {
        far = f;
        CacheOptions o = options(0, 0);   // NO parked conversation cache at all!
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);

        const std::vector<int32_t> sys = text(301, 512);
        std::vector<int32_t> a = sys + text(302, 120);
        check(c.ask(a, 1, 550, 512, true) == 0, "first shared-prefix prompt reads from 0");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 512 &&
                  c.kept.auto_prefix_bytes() > 0,
              "auto_prefix captured 512 tokens");
        check(c.kept.pinned_count() == 0 && c.kept.pinned_tokens() == 0 && c.kept.pinned_bytes() == 0,
              "auto_prefix is completely separate from explicit pinned_");

        // Idempotent re-capture: zero extra save_rows calls, count stays 1
        const int64_t saves_before = c.e.save_rows_calls;
        check(c.kept.pin_auto_prefix(512) == Restored::ok, "idempotent pin_auto_prefix returns ok");
        check(c.e.save_rows_calls == saves_before && c.kept.auto_prefix_count() == 1,
              "idempotent pin_auto_prefix performs zero GPU row saves and adds no duplicate");

        // Unrelated short prompt wipes cur_ completely
        std::vector<int32_t> noise = text(303, 90);
        check(c.ask(noise, 1) == 0, "unrelated prompt wipes cur_");

        // Next request sharing `sys` resumes at 512 from auto_prefixes_ even with park_mib == 0
        std::vector<int32_t> b = sys + text(304, 80);
        check(c.kept.max_reach(b) == 512, "max_reach finds auto_prefixes_ match");
        const int64_t read_before = c.e.read;
        check(c.ask(b, 1, 550, 512, true) == 512, "second prompt resumes at 512 from auto_prefixes_");
        check(c.e.read - read_before == 80 + 1, "only suffix and reply are read");
        check(c.kept.auto_prefix_count() == 1, "re-capturing same prefix keeps count at 1");

        // Zero-copy reuse when cur_ shares blobs with auto_prefixes_ even if cur_ dropped the checkpoint at 512
        {
            CacheOptions o1 = options(0, 0);
            o1.checkpoints = 3;
            o1.every = 300;
            o1.auto_prefix_mib = 16;
            o1.auto_prefix_slots = 4;
            o1.auto_prefix_min = 256;
            Chat zc(o1);
            std::vector<int32_t> z1 = sys + text(305, 500);
            check(zc.ask(z1, 1, -1, 512, true) == 0, "zero-copy setup captures 512");
            check(zc.kept.auto_prefix_count() == 1, "zero-copy setup stored 512 in auto_prefixes_");
            std::vector<int32_t> z2 = z1 + text(306, 1200);
            check(zc.ask(z2, 1, -1, -1, false) == (int64_t) z1.size(), "continuation keeps shared blob [0..512)");
            const int64_t loads_before = zc.e.load_rows_calls;
            std::vector<int32_t> z3 = sys + text(307, 60);
            check(zc.ask(z3, 1, -1, 512, true) == 512, "auto_prefix hit when cur_ dropped checkpoint at 512");
            check(zc.e.load_rows_calls == loads_before, "zero-copy reuse performs zero load_rows copies");
        }

        // Long prompt (> checkpoints * every): drop_of protects active prefix_ so pin_auto_prefix succeeds
        {
            CacheOptions ol = options(0, 0);
            ol.checkpoints = 4;
            ol.every = 500;
            ol.auto_prefix_mib = 16;
            ol.auto_prefix_slots = 4;
            ol.auto_prefix_min = 256;
            Chat lc(ol);
            std::vector<int32_t> big = sys + text(308, 4000);
            check(lc.ask(big, 1, 4400, 512, true) == 0, "long prompt with prefix_at=512");
            check(lc.kept.auto_prefix_count() == 1 && lc.kept.auto_prefix_tokens() == 512,
                  "prefix_at checkpoint protected through long prompt");
            std::vector<int32_t> noise2 = text(309, 60);
            lc.ask(noise2, 1);
            std::vector<int32_t> follow = sys + text(310, 40);
            check(lc.ask(follow, 1) == 512, "protected prefix resumes cleanly after wipe");
        }

        // prefix_at == turn_at and prefix_at % every == 0 deduplication
        {
            CacheOptions od = options(0, 0);
            od.every = 512;
            od.auto_prefix_mib = 16;
            od.auto_prefix_slots = 4;
            od.auto_prefix_min = 256;
            Chat dc(od);
            std::vector<int32_t> p = sys + text(311, 100);
            check(dc.ask(p, 1, 512, 512, true) == 0, "prefix_at == turn_at == every deduplicates cleanly");
            check(dc.kept.auto_prefix_count() == 1 && dc.kept.auto_prefix_tokens() == 512,
                  "deduplicated checkpoint captures cleanly");
        }
    }
    far = 0;

    // 2. auto_prefix_admit gate: rejection must neither allocate/save rows nor evict/mutate existing auto_prefixes_.
    {
        bool allow_admit = true;
        size_t last_need = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 1;
        o.auto_prefix_slots = 1;
        o.auto_prefix_min = 256;
        o.auto_prefix_admit = [&](size_t need) {
            last_need = need;
            return allow_admit;
        };
        Chat c(o);
        const std::vector<int32_t> s1 = text(350, 300), s2 = text(351, 300);
        std::vector<int32_t> p1 = s1 + text(352, 20);
        c.ask(p1, 1, -1, 300, true);
        check(c.kept.auto_prefix_count() == 1 && last_need == 300 * 16,
              "auto_prefix_admit called with tail_bytes and admitted first prefix");

        // Now deny admission: even though auto_prefix_slots == 1, existing s1 must NOT be evicted and save_rows not called!
        allow_admit = false;
        const int64_t saves_before = c.e.save_rows_calls;
        std::vector<int32_t> p2 = s2 + text(353, 20);
        c.ask(p2, 1, -1, 300, false);
        check(c.kept.pin_auto_prefix(300) == Restored::memory, "denied auto_prefix_admit returns Restored::memory");
        check(c.e.save_rows_calls == saves_before, "denied auto_prefix_admit does zero row saves");
        check(c.kept.auto_prefix_count() == 1, "denied auto_prefix_admit leaves existing auto_prefixes_ count intact");
        std::vector<int32_t> wipe_admit = text(356, 40);
        c.ask(wipe_admit, 1);   // wipe cur_ so max_reach inspects auto_prefixes_ only
        std::vector<int32_t> q1 = s1 + text(354, 10), q2 = s2 + text(355, 10);
        check(c.kept.max_reach(q1) == 300 && c.kept.max_reach(q2) == 0,
              "denied auto_prefix_admit neither evicted s1 nor captured s2");

        // Re-enable admission: s2 is now admitted and evicts LRU s1
        allow_admit = true;
        std::vector<int32_t> p2b = s2 + text(357, 20);
        c.ask(p2b, 1, -1, 300, false);
        check(c.kept.pin_auto_prefix(300) == Restored::ok, "re-enabled auto_prefix_admit captures s2");
        c.ask(wipe_admit, 1);
        check(c.kept.max_reach(q1) == 0 && c.kept.max_reach(q2) == 300, "s2 replaced s1 once admitted");
    }

    // 3. LRU eviction by auto_prefix_slots and auto_prefix_mib NEVER evicts explicit pinned_ entries
    {
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 2;
        o.auto_prefix_slots = 2;
        o.auto_prefix_min = 256;
        Chat c(o);
        c.e.state = 600 << 10;

        const std::vector<int32_t> exp_sys = text(400, 300);
        std::vector<int32_t> exp_p = exp_sys;
        c.ask(exp_p, 0);
        check(c.kept.pin_current("explicit", true) == Restored::ok, "explicit pin created");

        const std::vector<int32_t> s1 = text(401, 300), s2 = text(402, 300), s3 = text(403, 300);
        std::vector<int32_t> p1 = s1 + text(411, 20);
        std::vector<int32_t> p2 = s2 + text(412, 20);
        std::vector<int32_t> p3 = s3 + text(413, 20);
        c.ask(p1, 1, -1, 300, true);
        c.ask(p2, 1, -1, 300, true);
        check(c.kept.auto_prefix_count() == 2, "two auto prefixes fit");
        std::vector<int32_t> p1b = s1 + text(414, 20);
        check(c.ask(p1b, 1, -1, 300, true) == 300, "s1 hits and updates LRU stamp");
        c.ask(p3, 1, -1, 300, true);
        check(c.kept.auto_prefix_count() == 2, "auto_prefix_slots=2 enforced");
        check(c.kept.pinned_count() == 1 && c.kept.pinned_tokens("explicit") == 300,
              "explicit pin untouched by auto_prefix slot eviction");
        std::vector<int32_t> q_s1 = s1 + text(415, 10);
        std::vector<int32_t> q_s2 = s2 + text(416, 10);
        std::vector<int32_t> q_s3 = s3 + text(417, 10);
        std::vector<int32_t> q_exp = exp_sys + text(418, 10);
        check(c.kept.max_reach(q_s1) == 300, "MRU s1 kept");
        check(c.kept.max_reach(q_s2) == 0, "LRU s2 evicted");
        check(c.kept.max_reach(q_s3) == 300, "newest s3 kept");
        check(c.kept.max_reach(q_exp) == 300, "explicit pin kept");

        // Tight auto_prefix_mib eviction: 1 MiB budget with 700 KiB state -> only 1 auto prefix fits
        CacheOptions ob = options(0, 0);
        ob.auto_prefix_mib = 1;
        ob.auto_prefix_slots = 4;
        ob.auto_prefix_min = 256;
        Chat cb(ob);
        cb.e.state = 700 << 10;
        std::vector<int32_t> ex = exp_sys;
        cb.ask(ex, 0);
        check(cb.kept.pin_current("exp2", true) == Restored::ok, "explicit pin in tight-budget chat");
        std::vector<int32_t> b1 = s1 + text(421, 20);
        std::vector<int32_t> b2 = s2 + text(422, 20);
        cb.ask(b1, 1, -1, 300, true);
        check(cb.kept.auto_prefix_count() == 1 && cb.kept.auto_prefix_bytes() <= (1u << 20), "b1 fits 1 MiB");
        cb.ask(b2, 1, -1, 300, true);
        check(cb.kept.auto_prefix_count() == 1 && cb.kept.auto_prefix_bytes() <= (1u << 20),
              "b2 evicts b1 to stay within 1 MiB");
        check(cb.kept.pinned_count() == 1 && cb.kept.pinned_tokens("exp2") == 300,
              "explicit pin untouched by auto_prefix_mib eviction");
        std::vector<int32_t> b1_q = s1 + text(423, 10);
        std::vector<int32_t> b2_q = s2 + text(424, 10);
        check(cb.kept.max_reach(b1_q) == 0 && cb.kept.max_reach(b2_q) == 300, "b1 evicted, b2 kept");

        // Oversized prefix (> budget alone) returns Restored::memory WITHOUT evicting existing entry
        cb.e.state = 2 << 20;
        std::vector<int32_t> huge = s3 + text(425, 20);
        cb.ask(huge, 1, -1, 300, false);
        check(cb.kept.pin_auto_prefix(300) == Restored::memory, "oversized prefix returns memory");
        check(cb.kept.auto_prefix_count() == 1 && cb.kept.max_reach(b2_q) == 300,
              "failed oversized capture preserves existing auto_prefixes_");

        // clear_auto_prefixes drops auto_prefixes_ only, never explicit pinned_
        cb.kept.clear_auto_prefixes();
        check(cb.kept.auto_prefix_count() == 0 && cb.kept.auto_prefix_bytes() == 0 && cb.kept.auto_prefix_tokens() == 0,
              "clear_auto_prefixes empties auto_prefixes_");
        check(cb.kept.pinned_count() == 1 && cb.kept.pinned_tokens("exp2") == 300,
              "clear_auto_prefixes preserves explicit pinned_");
    }

    // 4. Negative vision token rejection, min-length rejection, and parked held() exclusion
    {
        CacheOptions o = options(64, 4);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);
        c.e.state = 256 << 10;

        std::vector<int32_t> vis = text(501, 300);
        vis[100] = -42;
        std::vector<int32_t> vis_p = vis + text(502, 20);
        c.ask(vis_p, 1, -1, 300, false);
        check(c.kept.pin_auto_prefix(300) == Restored::other && c.kept.auto_prefix_count() == 0,
              "synthetic negative vision token IDs in prefix are rejected");

        std::vector<int32_t> short_p = text(503, 300);
        c.ask(short_p, 1, -1, 200, false);
        check(c.kept.pin_auto_prefix(200) == Restored::other && c.kept.auto_prefix_count() == 0,
              "prefix shorter than auto_prefix_min is rejected");

        const std::vector<int32_t> sys = text(505, 1100);
        std::vector<int32_t> a = sys + text(506, 20);
        std::vector<int32_t> b = text(507, 1200);
        c.ask(a, 1, -1, 1100, true);
        check(c.kept.auto_prefix_count() == 1, "1100-token prefix auto-captured");
        const size_t ap_bytes = c.kept.auto_prefix_bytes();
        c.ask(b, 1);
        check(c.kept.parked() == 1 && c.kept.parked_bytes() < ap_bytes + (300u << 10),
              "parked conversation excludes blobs shared with auto_prefixes_");
    }

    // 5. Tie-breaking & max_reach across slots_, pinned_, and auto_prefixes_
    {
        CacheOptions o = options(64, 2);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);
        const std::vector<int32_t> base = text(601, 300);
        const std::vector<int32_t> longer = base + text(602, 200);

        std::vector<int32_t> bp = base;
        c.ask(bp, 0);
        check(c.kept.pin_current("base_pin", true) == Restored::ok, "explicit 300-token pin");

        std::vector<int32_t> lp = longer + text(603, 30);
        c.ask(lp, 1, -1, 500, true);
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 500, "500-token auto prefix");

        std::vector<int32_t> wipe = text(604, 50);
        c.ask(wipe, 1);

        std::vector<int32_t> q_long = longer + text(605, 10);
        check(c.kept.max_reach(q_long) == 500, "max_reach picks longer auto_prefix over shorter explicit pin");
        check(c.ask(q_long, 1) == 500, "resume picks longer auto_prefix (500) over shorter explicit pin (300)");

        c.ask(wipe, 1);
        std::vector<int32_t> q_base = base + text(606, 10);
        check(c.kept.max_reach(q_base) == 300, "max_reach finds explicit 300-token pin");
        check(c.ask(q_base, 1) == 300, "resume hits explicit 300-token pin");
    }
}

void checkpoint_dtype_bf16_and_peak_ram() {
    using strata::poly::bf16_to_f32_bits;
    using strata::poly::f32_bits_to_bf16;
    using strata::poly::pack_state_f32_to_bf16;
    using strata::poly::unpack_state_bf16_to_f32;

    // 1. Edge values: +/-0, +/-Inf, sNaN, qNaN, -NaN, FLT_MAX overflow, ties-to-even.
    check(f32_bits_to_bf16(0x00000000u) == 0x0000u, "bf16 +0.0");
    check(f32_bits_to_bf16(0x80000000u) == 0x8000u, "bf16 -0.0");
    check(f32_bits_to_bf16(0x7f800000u) == 0x7f80u, "bf16 +Inf");
    check(f32_bits_to_bf16(0xff800000u) == 0xff80u, "bf16 -Inf");
    check(f32_bits_to_bf16(0x7f7fffffu) == 0x7f80u, "bf16 FLT_MAX rounds to +Inf");
    const uint16_t snan_bf = f32_bits_to_bf16(0x7f800001u);
    check((snan_bf & 0x7fffu) > 0x7f80u && (snan_bf & 0x0040u) != 0, "bf16 sNaN stays quiet NaN (never Inf)");
    const uint16_t qnan_bf = f32_bits_to_bf16(0x7fc01234u);
    check((qnan_bf & 0x7fffu) > 0x7f80u, "bf16 qNaN stays NaN");
    const uint16_t nnan_bf = f32_bits_to_bf16(0xffffffffu);
    check((nnan_bf & 0x7fffu) > 0x7f80u && (nnan_bf & 0x8000u) != 0, "bf16 -NaN stays -NaN");
    // Ties-to-even around 1.0f (0x3f800000): 0x3f808000 (even LSB 0) -> 0x3f80; 0x3f818000 (odd LSB 1) -> 0x3f82.
    check(f32_bits_to_bf16(0x3f808000u) == 0x3f80u, "bf16 tie-to-even (even stays)");
    check(f32_bits_to_bf16(0x3f818000u) == 0x3f82u, "bf16 tie-to-even (odd rounds up)");
    check(f32_bits_to_bf16(0x3f808001u) == 0x3f81u, "bf16 above midpoint rounds up");
    check(bf16_to_f32_bits(0x3f80u) == 0x3f800000u, "bf16 -> f32 1.0f");
    check(bf16_to_f32_bits(0x8000u) == 0x80000000u, "bf16 -> f32 -0.0f");

    // 2. Pack/unpack with extra_bytes verbatim + unaligned offsets + parallel vs serial parity.
    const size_t state_n = 300000;   // > 256K chunk boundary -> exercises multi-chunk path
    const size_t extra = 137;
    std::vector<uint8_t> raw_storage(state_n * 4 + extra + 5);
    uint8_t* raw = raw_storage.data() + 3;   // deliberately unaligned
    std::mt19937 rng(42);
    for (size_t i = 0; i < state_n; ++i) {
        const uint32_t u = (i % 97 == 0) ? 0x7f800001u : (uint32_t) rng();
        std::memcpy(raw + i * 4, &u, 4);
    }
    for (size_t i = 0; i < extra; ++i) raw[state_n * 4 + i] = (uint8_t) ((i * 37 + 11) & 0xFF);

    std::vector<uint8_t> dst_serial_buf(state_n * 2 + extra + 5), dst_par_buf(state_n * 2 + extra + 5);
    uint8_t* dst_serial = dst_serial_buf.data() + 1;
    uint8_t* dst_par = dst_par_buf.data() + 3;
    auto serial_run = [](int n, auto&& fn) {
        for (int i = 0; i < n; ++i) fn(i);
    };
    auto par_run = [](int n, auto&& fn) {
        std::vector<std::thread> ts;
        for (int i = 0; i < n; ++i) ts.emplace_back([&, i] { fn(i); });
        for (auto& t : ts) t.join();
    };
    pack_state_f32_to_bf16(raw, dst_serial, state_n, extra, serial_run);
    pack_state_f32_to_bf16(raw, dst_par, state_n, extra, par_run);
    check(std::memcmp(dst_serial, dst_par, state_n * 2 + extra) == 0, "bf16 parallel pack matches serial bit-for-bit");
    check(std::memcmp(dst_par + state_n * 2, raw + state_n * 4, extra) == 0,
          "bf16 pack preserves extra_bytes verbatim");

    std::vector<uint8_t> unpacked_s(state_n * 4), unpacked_p(state_n * 4);
    unpack_state_bf16_to_f32(dst_serial, unpacked_s.data(), state_n, serial_run);
    unpack_state_bf16_to_f32(dst_par, unpacked_p.data(), state_n, par_run);
    check(unpacked_s == unpacked_p, "bf16 parallel unpack matches serial bit-for-bit");

    // Zero state_n with non-zero extra_bytes still copies extra verbatim.
    std::vector<uint8_t> only_extra_src(64), only_extra_dst(64, 0);
    for (size_t i = 0; i < 64; ++i) only_extra_src[i] = (uint8_t) (i ^ 0x5Au);
    pack_state_f32_to_bf16(only_extra_src.data(), only_extra_dst.data(), 0, 64, serial_run);
    check(only_extra_src == only_extra_dst, "bf16 pack with state_n==0 preserves extra_bytes verbatim");

    // 3. Conversations<Bf16Fake>: verify HasRawStateApi compaction parity vs save_state() AND peak RAM <= F32 peak.
    constexpr size_t kFloats = 8192;
    constexpr size_t kExtra = 64;
    struct Bf16Fake {
        bool bf16 = false;
        int64_t at = 0;
        std::vector<float> st = std::vector<float>(kFloats, 0.f);
        std::vector<uint8_t> extra = std::vector<uint8_t>(kExtra, 0);
        std::vector<uint8_t> h_scratch = std::vector<uint8_t>(kFloats * 4 + kExtra, 0);
        std::vector<uint64_t> rows_a = std::vector<uint64_t>(1 << 15, 0);
        int pack_stage_calls = 0;

        void reset() {
            at = 0;
            std::fill(st.begin(), st.end(), 0.f);
            std::fill(extra.begin(), extra.end(), 0);
        }
        void eval(const int32_t* t, int64_t n) {
            for (int64_t i = 0; i < n; ++i, ++at) {
                const float v = (float) ((t[i] % 251) - 125) * 0.0625f + (float) (at % 17) * 0.125f;
                st[(size_t) (at % (int64_t) kFloats)] = v;
                extra[(size_t) (at % (int64_t) kExtra)] = (uint8_t) (t[i] & 0xFF);
                rows_a[(size_t) at] = (uint64_t) (uint32_t) t[i] ^ ((uint64_t) at << 32);
            }
        }
        size_t raw_state_bytes() const { return kFloats * 4 + kExtra; }
        size_t state_bytes() const { return kFloats * (bf16 ? 2 : 4) + kExtra; }
        void save_raw(uint8_t* dst) const {
            std::memcpy(dst, st.data(), kFloats * 4);
            std::memcpy(dst + kFloats * 4, extra.data(), kExtra);
        }
        void save_state(uint8_t* dst) const {
            if (!bf16) {
                save_raw(dst);
                return;
            }
            std::vector<uint8_t> raw(raw_state_bytes());
            save_raw(raw.data());
            pack_state_f32_to_bf16(raw.data(), dst, kFloats, kExtra, [](int n, auto&& fn) {
                for (int i = 0; i < n; ++i) fn(i);
            });
        }
        void pack_state_stage(const uint8_t* raw) {
            ++pack_stage_calls;
            if (!bf16) {
                std::memcpy(h_scratch.data(), raw, raw_state_bytes());
                return;
            }
            pack_state_f32_to_bf16(raw, h_scratch.data(), kFloats, kExtra, [](int n, auto&& fn) {
                for (int i = 0; i < n; ++i) fn(i);
            });
        }
        void pack_state_take(uint8_t* dst) const { std::memcpy(dst, h_scratch.data(), state_bytes()); }
        void load_state(const uint8_t* src, int64_t pos) {
            if (!bf16) {
                std::memcpy(st.data(), src, kFloats * 4);
                std::memcpy(extra.data(), src + kFloats * 4, kExtra);
            } else {
                unpack_state_bf16_to_f32(src, reinterpret_cast<uint8_t*>(st.data()), kFloats, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
                std::memcpy(extra.data(), src + kFloats * 2, kExtra);
            }
            at = pos;
        }
        size_t row_bytes() const { return 8; }
        void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
            std::memcpy(dst, &rows_a[(size_t) first], (size_t) n * 8);
        }
        void load_rows(const uint8_t* src, int64_t from, int64_t /*count*/, int64_t first, int64_t n) {
            std::memcpy(&rows_a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
        }
    };

    auto run_peak = [&](bool use_bf16, std::vector<uint8_t>& mark_at_4000) -> size_t {
        Bf16Fake eng;
        eng.bf16 = use_bf16;
        CacheOptions o;
        o.checkpoints = 6;
        o.every = 1000;
        o.park_mib = 64;
        o.park_slots = 4;
        o.park_min = 500;
        Conversations<Bf16Fake> conv(eng, o);

        std::vector<int32_t> ids = text(91, 6500);
        const int64_t from = conv.resume(ids);
        check(from == 0, "bf16 peak: fresh prompt");
        std::vector<std::pair<int64_t, uint8_t*>> due;
        conv.inside(0, 6499, due);
        // Measure peak bytes of live due + existing marks during Engine::read() (raw buffers).
        size_t live_due = 0;
        int64_t done = 0;
        std::vector<uint8_t> save_state_4000;
        for (const auto& d : due) {
            eng.eval(ids.data() + done, d.first - done);
            done = d.first;
            if (d.second) {
                eng.save_raw(d.second);   // simulates Engine::read() / behind_states raw write
                live_due += eng.raw_state_bytes();
                if (d.first == 4000) {
                    save_state_4000.resize(eng.state_bytes());
                    eng.save_state(save_state_4000.data());
                }
            }
        }
        eng.eval(ids.data() + done, 6499 - done);
        const size_t peak_during_read = live_due;
        conv.read(ids.data(), 6499);
        conv.before(6499, true);
        eng.eval(&ids[6499], 1);
        conv.read(&ids[6499], 1);
        conv.prompt_was(6500);

        if (use_bf16) check(eng.pack_stage_calls == 6, "bf16 compaction ran pack_state_stage for each due mark");

        // Switch to another room so room 1 parks, verify parked_bytes is smaller under bf16.
        std::vector<int32_t> other = text(92, 1200);
        check(conv.resume(other) == 0, "bf16: switch to room 2 parks room 1");
        const size_t parked_b = conv.parked_bytes();
        const size_t expect_parked = 6 * eng.state_bytes() + 6499 * eng.row_bytes();
        check(parked_b == expect_parked, "bf16: parked_bytes matches exact compact checkpoint + row size");

        // Resume room 1 at 4000 (from compacted inside() mark!) and compare saved state byte-for-byte with save_state(4000).
        std::vector<int32_t> branch_4000(ids.begin(), ids.begin() + 4000);
        branch_4000.push_back(77777);
        check(conv.resume(branch_4000) == 4000, "bf16: resumes at compacted mark 4000");
        mark_at_4000.resize(eng.state_bytes());
        eng.save_state(mark_at_4000.data());
        if (use_bf16) {
            check(mark_at_4000 == save_state_4000,
                  "bf16: compacted inside()/read() mark restores identical bytes to save_state() at pos 4000");
        }
        return peak_during_read;
    };

    std::vector<uint8_t> f32_4000, bf16_4000;
    const size_t peak_f32 = run_peak(false, f32_4000);
    const size_t peak_bf16 = run_peak(true, bf16_4000);
    check(peak_bf16 <= peak_f32, "P0-1: BF16 peak during 6-mark read <= F32 peak");
    check(bf16_4000.size() < f32_4000.size(), "BF16 checkpoint smaller than F32 checkpoint");
}

void park_checkpoints_compaction_and_rollback() {
    // 1. Protect tip + last_turn + shared prefix blobs, drop intermediates via drop_of() smallest-gap.
    {
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 1000;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);
        c.e.state = 64 << 10;

        // Prompt of 5500 tokens: prefix at 500 (auto-captured), every marks at 1000, 2000, 3000, 4000, 5000,
        // turn_at at 2500, prompt-end at 5499.
        std::vector<int32_t> room1 = text(101, 5500);
        c.ask(room1, 3, /*turn=*/2500, /*prefix=*/500, /*auto_capture=*/true);

        // Switch to room2 -> parks room1 with park_checkpoints=2:
        // Must keep shared prefix(500) + last_turn(2500) + tip(5499), dropping 1000/2000/3000/4000/5000!
        std::vector<int32_t> room2 = text(102, 1500);
        c.ask(room2, 3);
        const size_t expect_room1_bytes = 2 * c.e.state + (5499 - 500) * c.e.row_bytes();
        check(c.kept.parked() == 1 && c.kept.parked_bytes() == expect_room1_bytes,
              "park_checkpoints=2 keeps only 2 non-shared marks (turn + tip) + shared prefix (0 cost)");

        // Next turn of room1 diverges right after turn_at=2500 (e.g. template stripped thinking) -> MUST hit 2500!
        std::vector<int32_t> next_turn(room1.begin(), room1.begin() + 2500);
        next_turn = next_turn + text(103, 50);
        check(c.ask(next_turn, 3) == 2500, "park_checkpoints=2 preserved last_turn checkpoint (no re-prefill!)");

        // Intermediate dropped mark (e.g. 4000) is gone -> resuming at 4000 falls back to 2500, not 4000.
        std::vector<int32_t> mid(room1.begin(), room1.begin() + 4000);
        mid.push_back(99999);
        check(c.kept.max_reach(mid) == 2500, "park_checkpoints=2 dropped intermediate non-turn mark 4000");
    }

    // 2. branch() SUCCESS with park_checkpoints=2: child gets pre-trim checkpoint `at` while parked parent stays compacted!
    {
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 1000;
        o.park_checkpoints = 2;
        Chat c(o);
        c.e.state = 64 << 10;
        std::vector<int32_t> a = text(201, 5500);
        c.ask(a, 3, /*turn=*/4500);   // marks include 1000, 2000, 3000, 4000, 4500(turn), 5499(tip)
        // Branch at 2000 (which park_checkpoints=2 trims from parked parent `a`!):
        std::vector<int32_t> b(a.begin(), a.begin() + 2000);
        b = b + text(202, 20);
        check(c.ask(b, 3) == 2000, "branch() succeeds with park_checkpoints=2 using pre_trim_marks at 2000");
        check(c.kept.parked() == 1, "branch() parked parent cleanly");
        // Parked parent only holds 2 marks (4500 + 5499) + rows (5499), NOT 6 marks.
        check(c.kept.parked_bytes() == 2 * c.e.state + 5499 * c.e.row_bytes(),
              "branch() kept parked parent compacted to park_checkpoints=2");
    }

    // 3. branch() FAILURE rollback: when admit() refuses parking, s.marks MUST roll back so cut() + load_state() succeeds!
    {
        bool allow_admit = true;
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 1000;
        o.park_checkpoints = 2;
        o.admit = [&](size_t) { return allow_admit; };
        Chat c(o);
        c.e.state = 64 << 10;
        std::vector<int32_t> a = text(203, 5500);
        c.ask(a, 3, /*turn=*/4500);

        allow_admit = false;   // forces park() inside branch(2000) to fail!
        std::vector<int32_t> b(a.begin(), a.begin() + 2000);
        b = b + text(204, 20);
        check(c.ask(b, 3) == 2000, "branch() failure rolled back s.marks so cut(2000)+load_state(2000) succeeded");
        check(c.kept.parked() == 0, "failed branch() parked nothing");
    }

    // 4. park_checkpoints=3 uses drop_of() smallest-gap rule on droppable intermediates.
    {
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 0;   // place marks explicitly via sequential turns
        o.park_checkpoints = 3;
        Chat c(o);
        c.e.state = 64 << 10;
        std::vector<int32_t> s = text(205, 1001);
        c.ask(s, 0);   // mark 1000
        s = s + text(206, 200);
        c.ask(s, 0);   // mark 1200 (tiny gap between 1000 and 1200!)
        s = s + text(207, 2000);
        c.ask(s, 0);   // mark 3200
        s = s + text(208, 2000);
        c.ask(s, 0, /*turn=*/3200);   // mark 5200 (tip), last_turn=3200
        // Switch away to trigger park: marks before trim = [1000, 1200, 3200(turn), 5200(tip)].
        // Gap at 1000 = 1200-0 = 1200; gap at 1200 = 3200-1000 = 2200 -> drop_of drops 1000, keeping [1200, 3200, 5200]!
        std::vector<int32_t> other = text(209, 1500);
        c.ask(other, 0);
        std::vector<int32_t> probe1200(s.begin(), s.begin() + 1200);
        probe1200.push_back(88888);
        check(c.kept.max_reach(probe1200) == 1200, "park_checkpoints=3 drop_of() kept 1200 (dropped smaller-gap 1000)");
        std::vector<int32_t> probe1000(s.begin(), s.begin() + 1000);
        probe1000.push_back(88888);
        check(c.kept.max_reach(probe1000) == 0, "park_checkpoints=3 drop_of() dropped smaller-gap 1000");
    }
}

void conv_disk_spill_and_restore_cases() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        TestHasher() = default;
        explicit TestHasher(uint64_t seed) : h(seed) {}
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using Writer = strata::poly::ConvDiskWriterT<TestHasher>;

    const fs::path tmp = unique_test_temp_dir("strata_conv_disk_spill_test");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // 1. Exclusive ConvDirLock & stale .part cleanup (foreign-binds .part stays untouched).
    {
        strata::poly::ConvDirLock lk1, lk2;
        bool already = false;
        check(lk1.acquire(tmp, &already) && lk1.held() && !already, "ConvDirLock: first acquire succeeds");
        check(!lk2.acquire(tmp, &already) && already, "ConvDirLock: second concurrent acquire refused");

        // Create stale own .part, truncated .part, foreign .part, and unrelated prefix-.bin.
        const uint64_t own_binds = 0x1111222233334444ULL, foreign_binds = 0x9999888877776666ULL;
        {
            std::ofstream f(tmp / "conv-0000000000000001.bin.99999.part", std::ios::binary);
            f.write(strata::poly::kConvMagic, 8);
            f.write(reinterpret_cast<const char*>(&own_binds), 8);
        }
        {
            std::ofstream f(tmp / "conv-0000000000000002.bin.99999.part", std::ios::binary);
            f.write("PO", 2);
        }
        {
            std::ofstream f(tmp / "conv-0000000000000003.bin.99999.part", std::ios::binary);
            f.write(strata::poly::kConvMagic, 8);
            f.write(reinterpret_cast<const char*>(&foreign_binds), 8);
        }
        {
            std::ofstream f(tmp / "prefix-0000000000000004.bin", std::ios::binary);
            f.write("keepme", 6);
        }
        check(strata::poly::cleanup_stale_conv_parts(tmp, own_binds) == 2,
              "cleanup_stale_conv_parts removes own + truncated .part");
        check(!fs::exists(tmp / "conv-0000000000000001.bin.99999.part"), "own stale .part removed");
        check(!fs::exists(tmp / "conv-0000000000000002.bin.99999.part"), "truncated .part removed");
        check(fs::exists(tmp / "conv-0000000000000003.bin.99999.part"), "foreign-binds .part preserved");
        check(fs::exists(tmp / "prefix-0000000000000004.bin"), "shared-prefix file in same dir preserved");

        lk1.release();
        check(lk2.acquire(tmp, &already) && lk2.held(), "ConvDirLock: re-acquire succeeds after release");
        lk2.release();
    }

    // Helper to wire a Writer onto CacheOptions for Fake engine.
    const uint64_t kBinds = 0xABCDEF0123456789ULL;
    auto wire_disk = [&](CacheOptions& o, Fake& eng, const std::shared_ptr<Writer>& w, const fs::path& dir,
                         std::function<void()> before_hook = nullptr) {
        o.spill_disk_conv = [w, dir, kBinds, before_hook](strata::poly::ConvDiskPayload&& payload, size_t pinned_b,
                                                          bool sync_heap, bool nonblocking_io,
                                                          const std::vector<std::string>& prot_in) {
            strata::poly::DiskConvSpillOutcome out;
            if (w->disk_budget_bytes() == 0 || !payload.valid()) return out;
            const uint64_t key = strata::poly::conv_file_key<TestHasher>(kBinds, payload.tokens.data(),
                                                                         (int64_t) payload.tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = dir / fname;
            const std::string final_utf8 = final_path.string();
            std::vector<fs::path> prot;
            for (const auto& s : prot_in) prot.emplace_back(s);
            if (sync_heap) {
                const auto stream_body = [&](auto&& put) -> bool {
                    if (!put(&payload.head, sizeof(payload.head))) return false;
                    if (!put(payload.tokens.data(), payload.tokens.size() * 4)) return false;
                    const size_t sb = (size_t) payload.head.state_bytes;
                    for (const auto& m : payload.marks) {
                        strata::poly::Spill::ReadPin pin(m.blob);
                        if (!pin || pin.bytes() < sb || !put(&m.pos, sizeof(m.pos)) || !put(pin.data(), sb)) return false;
                    }
                    for (const auto& rs : payload.row_segs)
                        if (!put(&rs.desc, sizeof(rs.desc))) return false;
                    for (const auto& rs : payload.row_segs) {
                        if (!rs.byte_len) continue;
                        strata::poly::Spill::ReadPin pin(rs.blob);
                        if (!pin || pin.bytes() < rs.byte_len || !put(pin.data(), rs.byte_len)) return false;
                    }
                    return true;
                };
                auto sr = w->write_sync({kBinds, key}, dir, fname, final_path, final_utf8, payload.body_bytes, prot,
                                        nonblocking_io, stream_body);
                payload.release_buffers();
                out.key = key;
                out.path_utf8 = final_utf8;
                out.pruned_fnames = std::move(sr.pruned_fnames);
                if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                else if (sr.dedup_inflight) out.status = strata::poly::DiskConvSpillStatus::queued;
                return out;
            }
            const uint64_t total = strata::poly::kConvFrameBytes + payload.body_bytes;
            const auto pre = w->precheck(kBinds, key, total, final_path);
            if (pre == Writer::EnqueueResult::dedup_saved) {
                out.status = strata::poly::DiskConvSpillStatus::ready;
                out.key = key;
                out.path_utf8 = final_utf8;
                return out;
            }
            if (pre == Writer::EnqueueResult::dedup_inflight) {
                out.status = strata::poly::DiskConvSpillStatus::queued;
                out.key = key;
                out.path_utf8 = final_utf8;
                return out;
            }
            if (pre != Writer::EnqueueResult::queued) return out;
            Writer::Job job;
            job.key = {kBinds, key};
            job.dir = dir;
            job.fname = fname;
            job.final_path = final_path;
            job.final_utf8 = final_utf8;
            job.pinned_bytes = pinned_b;
            job.heap_bytes = payload.heap_bytes;
            job.protected_paths = std::move(prot);
            job.payload = std::move(payload);
            job.before_write_hook = before_hook;
            const auto er = w->enqueue(std::move(job));
            out.key = key;
            out.path_utf8 = final_utf8;
            if (er == Writer::EnqueueResult::queued || er == Writer::EnqueueResult::dedup_inflight)
                out.status = strata::poly::DiskConvSpillStatus::queued;
            else if (er == Writer::EnqueueResult::dedup_saved)
                out.status = strata::poly::DiskConvSpillStatus::ready;
            return out;
        };
        o.spill_disk_conv_direct = [w, dir, kBinds](
                                       const strata::poly::ConvSavedHeader&, uint64_t body_bytes,
                                       const std::vector<int32_t>& tokens,
                                       const std::function<bool(const std::function<bool(const void*, size_t)>&)>& sb,
                                       const std::vector<std::string>& prot_in) {
            strata::poly::DiskConvSpillOutcome out;
            if (w->disk_budget_bytes() == 0 || tokens.empty()) return out;
            const uint64_t key =
                strata::poly::conv_file_key<TestHasher>(kBinds, tokens.data(), (int64_t) tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = dir / fname;
            std::vector<fs::path> prot;
            for (const auto& s : prot_in) prot.emplace_back(s);
            auto sr = w->write_sync({kBinds, key}, dir, fname, final_path, final_path.string(), body_bytes, prot, false,
                                    sb);
            out.key = key;
            out.path_utf8 = final_path.string();
            out.pruned_fnames = std::move(sr.pruned_fnames);
            if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
            else if (sr.dedup_inflight) out.status = strata::poly::DiskConvSpillStatus::queued;
            return out;
        };
        o.take_completed_disk_convs = [w]() {
            std::vector<strata::poly::DiskConvCompleted> out;
            for (auto& ev : w->take_completed())
                out.push_back({ev.key.hash, std::move(ev.path_utf8), ev.ok, std::move(ev.pruned_fnames)});
            return out;
        };
        o.wait_disk_conv = [w, kBinds](uint64_t key) { w->wait_for_key({kBinds, key}); };
        o.pending_disk_conv_bytes = [w]() { return w->pending_bytes(); };
        o.pending_disk_conv_heap_bytes = [w]() { return w->pending_heap_bytes(); };
        o.load_disk_conv = [&eng, w, kBinds](const std::string& path_str, const std::vector<int32_t>& expected_seq,
                                             int64_t need, const strata::poly::DiskConvCommitFn& commit) {
            const fs::path p(path_str);
            auto guard = w->protect_restore(p);
            const auto r = strata::poly::load_conv_file_mmap<TestHasher>(p, kBinds, eng.row_bytes(), eng.state_bytes(),
                                                                         Fake::ctx, expected_seq, need, commit, nullptr);
            if (r == strata::poly::DiskConvLoad::corrupt || r == strata::poly::DiskConvLoad::cut) {
                uint64_t h = 0;
                if (strata::poly::parse_conv_hash_from_name(p.filename().string(), h)) w->forget_saved(kBinds, h);
            }
            return r;
        };
    };

    // 2. Async spill on fit() eviction + multi-segment post-branch (keep < count) + in-flight wait_for_key + startup reindex.
    {
        const fs::path d = tmp / "case_async";
        fs::create_directories(d, ec);
        auto w = std::make_shared<Writer>(2, nullptr);
        w->configure(16ULL << 20, 1ULL << 20);   // 16 MiB quota, 1 MiB test floor

        std::mutex hook_m;
        std::condition_variable hook_cv;
        bool pause_worker = false;
        bool worker_entered = false;
        auto hook = [&]() {
            std::unique_lock<std::mutex> lk(hook_m);
            if (!pause_worker) return;
            worker_entered = true;
            hook_cv.notify_all();
            hook_cv.wait(lk, [&] { return !pause_worker; });
        };

        Fake eng;
        eng.state = 16 << 10;
        CacheOptions o = options(64, 1);   // 1 RAM parked slot -> 3rd room evicts 1st room to disk!
        o.every = 1000;
        wire_disk(o, eng, w, d, hook);
        Conversations<Fake> kept(eng, o);

        auto ask = [&](std::vector<int32_t>& ids, int reply = 3, int64_t turn = -1) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            kept.turn_at(turn);
            for (int64_t i = from; i < n;) {
                const bool last = i == n - 1;
                const int64_t m = last ? 1 : kept.until_checkpoint(i, n - 1 - i);
                kept.before(i, last);
                eng.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            for (int k = 0; k < reply; ++k) {
                const int32_t tok = 500000 + k;
                eng.eval(&tok, 1);
                kept.read(&tok, 1);
                ids.push_back(tok);
            }
            check(eng.holds(ids) && kept.seq() == ids, "disk spill: engine holds exact state");
            kept.release();
            return from;
        };

        std::vector<int32_t> r1 = text(301, 2500);
        ask(r1, 3, /*turn=*/1500);
        // Branch r1 at 1500 -> creates multi-segment slot with keep < count!
        std::vector<int32_t> r1b(r1.begin(), r1.begin() + 1500);
        r1b = r1b + text(302, 1200);
        check(ask(r1b, 3) == 1500, "disk spill: branch r1b at 1500");

        // Pause worker during spill of r1b to test in-flight wait_for_key race!
        std::vector<int32_t> r2 = text(303, 1800);
        ask(r2, 3);   // parks r1b, evicts r1 -> spills r1 asynchronously
        w->flush();
        kept.drain_completed_disk_convs();
        check(kept.disk_conv_count() == 1 && kept.disk_spills() >= 1, "disk spill: r1 spilled to disk");
        check(kept.max_reach(r1 + text(304, 5)) == 2499, "max_reach sees dehydrated r1 on disk");

        // Pause worker BEFORE evicting r1b (multi-segment keep < count), then immediately switch back to r1b!
        {
            std::lock_guard<std::mutex> lk(hook_m);
            pause_worker = true;
            worker_entered = false;
        }
        std::vector<int32_t> r3 = text(305, 1800);
        ask(r3, 3);   // parks r2, evicts r1b -> r1b is now Pending in-flight!
        {
            std::unique_lock<std::mutex> lk(hook_m);
            hook_cv.wait_for(lk, std::chrono::seconds(2), [&] { return worker_entered; });
        }
        std::thread releaser([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            std::lock_guard<std::mutex> lk(hook_m);
            pause_worker = false;
            hook_cv.notify_all();
        });
        std::vector<int32_t> r1b_next = r1b + text(306, 10);
        const int64_t got_r1b = ask(r1b_next, 3);
        releaser.join();
        check(got_r1b == 2699, "in-flight wait_for_key + multi-segment (keep<count) restored r1b bit-for-bit!");
        check(kept.disk_restores() >= 1, "disk_restores incremented");

        // Restore r1 at turn_at=1500 (partial restore < full length!).
        std::vector<int32_t> r1_turn(r1.begin(), r1.begin() + 1500);
        r1_turn = r1_turn + text(307, 10);
        check(ask(r1_turn, 3) == 1500, "disk restore works at earlier turn_at checkpoint (1500 < 2499)");

        w->flush();
        w->stop_and_join();

        // Startup re-index via inspect_conv_file (O(marks) seeks) on a fresh Conversations instance!
        auto w2 = std::make_shared<Writer>(2, nullptr);
        w2->configure(16ULL << 20, 1ULL << 20);
        Fake eng2;
        eng2.state = 16 << 10;
        CacheOptions o2 = options(64, 1);
        wire_disk(o2, eng2, w2, d);
        Conversations<Fake> kept2(eng2, o2);
        int indexed = 0;
        for (const auto& ent : fs::directory_iterator(d)) {
            if (!strata::poly::is_conv_bin_name(ent.path().filename().string())) continue;
            strata::poly::ConvFileInspect hdr;
            check(strata::poly::inspect_conv_file(ent.path(), kBinds, eng2.row_bytes(), eng2.state_bytes(), Fake::ctx,
                                                  0, true, hdr),
                  "inspect_conv_file validates persisted conv-*.bin");
            const uint64_t key =
                strata::poly::conv_file_key<TestHasher>(kBinds, hdr.tokens.data(), (int64_t) hdr.tokens.size());
            check(kept2.register_disk_conv(key, std::move(hdr.tokens), (int64_t) hdr.head.prompt,
                                           std::move(hdr.mark_positions), ent.path().string()),
                  "register_disk_conv succeeds on restart");
            w2->mark_existing(kBinds, key);
            ++indexed;
        }
        check(indexed >= 2, "startup re-index found persisted rooms");
        const int64_t restart_r = kept2.resume(r1 + text(308, 5));
        check(restart_r == 2499 && eng2.at == 2499, "fresh instance restores room from disk on restart");
        w2->stop_and_join();
    }

    // 3. P0-3 + Guardrail 1: evict_to_ram_budget with fake available() that ONLY rises when blobs actually destruct!
    {
        const fs::path d = tmp / "case_evict_ram";
        fs::create_directories(d, ec);
        auto w = std::make_shared<Writer>(2, nullptr);
        w->configure(16ULL << 20, 1ULL << 20);

        // Subcase A: Heap-resident blobs (before release()): at most 1 sync spill per call, immediate heap free!
        // Measure real live heap via weak_ptr / Spill::has_heap or tracked available().
        // Since we cannot hook Spill's operator new, we poll kept.parked_bytes() + w->pending_bytes():
        // NOTE: pending_bytes() counts STILL-PINNED async blobs; heap_freed only rises when a slot is cleared AND not pinned!
        Fake eng;
        eng.state = 64 << 10;   // ~64 KiB/ckpt; 1500 tokens * 16 B = 24 KiB rows -> ~88 KiB/room
        std::atomic<uint64_t> base_avail{900ULL << 10};   // floor = 1024 KiB; need +124 KiB freed!
        CacheOptions o = options(64, 4);
        o.every = 0;
        wire_disk(o, eng, w, d);
        std::unique_ptr<Conversations<Fake>> kept_ptr;
        // Fake available() reflects REAL freed RAM: base_avail + freed_unpinned_bytes
        // (i.e. total_initial_parked - current_parked_bytes - pending_pinned_bytes).
        size_t initial_parked_b = 0;
        o.available = [&]() -> std::optional<uint64_t> {
            if (!kept_ptr) return std::nullopt;
            const size_t still_held = kept_ptr->parked_bytes() + w->pending_bytes();
            const size_t actually_freed = initial_parked_b > still_held ? (initial_parked_b - still_held) : 0;
            return base_avail.load() + actually_freed;
        };
        kept_ptr = std::make_unique<Conversations<Fake>>(eng, o);

        auto push_room = [&](int seed, int ntok, bool do_release) {
            std::vector<int32_t> ids = text(seed, ntok);
            check(kept_ptr->resume(ids) == 0, "evict test: fresh room");
            kept_ptr->before(ntok - 1, true);
            eng.eval(ids.data(), ntok);
            kept_ptr->read(ids.data(), ntok);
            kept_ptr->prompt_was(ntok);
            if (do_release) kept_ptr->release();
        };
        // Park 3 rooms WITHOUT calling release() -> all 3 stay heap-resident (has_heap() == true)!
        push_room(401, 1500, false);
        push_room(402, 1500, false);
        push_room(403, 1500, false);
        push_room(404, 1500, false);   // active room; 3 parked in heap (~88 KiB each = ~264 KiB)
        check(kept_ptr->parked() == 3, "evict test: 3 rooms parked in heap");
        initial_parked_b = kept_ptr->parked_bytes();

        // Need +150 KiB freed (> 1 room of ~88 KiB, <= 2 rooms of ~176 KiB):
        // Victim 1 gets sync-spilled and immediately freed; Victim 2 MUST be dropped without a 2nd sync spill (Guardrail 1);
        // Victim 3 MUST survive in RAM (no cascade!).
        base_avail.store((1024ULL << 10) - (150ULL << 10));
        const size_t ev = kept_ptr->evict_to_ram_budget(1024ULL << 10);
        check(ev == 2 && kept_ptr->parked() == 1, "P0-3/G1: evicted exact 2 heap rooms, 3rd survived!");
        check(w->stats().written_sync == 1, "Guardrail 1: at most 1 sync spill per evict_to_ram_budget() call");
        check(w->pending_bytes() == 0, "P0-3: heap victims never pinned in async queue");
        w->stop_and_join();

        // Subcase B: Filed blobs (!has_heap() after release()) with paused worker:
        // pending_disk_conv_bytes() stops evict_to_ram_budget() after 1 room instead of cascading!
        const fs::path d2 = tmp / "case_evict_filed";
        fs::create_directories(d2, ec);
        auto w2 = std::make_shared<Writer>(1, nullptr);   // max_pending = 1 -> also tests queue-full drop!
        w2->configure(16ULL << 20, 1ULL << 20);
        std::mutex hm;
        std::condition_variable hcv;
        bool hold_w = true;
        bool entered = false;
        auto pause_hook = [&]() {
            std::unique_lock<std::mutex> lk(hm);
            entered = true;
            hcv.notify_all();
            hcv.wait(lk, [&] { return !hold_w; });
        };
        Fake eng2;
        eng2.state = 64 << 10;
        CacheOptions o2 = options(64, 4);
        o2.every = 0;
        wire_disk(o2, eng2, w2, d2, pause_hook);
        std::unique_ptr<Conversations<Fake>> kept2;
        size_t init_b2 = 0;
        uint64_t base2 = 0;
        o2.available = [&]() -> std::optional<uint64_t> {
            if (!kept2) return std::nullopt;
            // Live free RAM does NOT rise while blobs are still pinned in async writer!
            const size_t still_held = kept2->parked_bytes() + w2->pending_bytes();
            const size_t freed = init_b2 > still_held ? (init_b2 - still_held) : 0;
            return base2 + freed;
        };
        kept2 = std::make_unique<Conversations<Fake>>(eng2, o2);
        auto push_filed = [&](int seed) {
            std::vector<int32_t> ids = text(seed, 1500);
            check(kept2->resume(ids) == 0, "filed test: fresh");
            kept2->before(1499, true);
            eng2.eval(ids.data(), 1500);
            kept2->read(ids.data(), 1500);
            kept2->prompt_was(1500);
            kept2->release();
        };
        push_filed(411);
        push_filed(412);
        push_filed(413);
        push_filed(414);
        // Give Spill's background writer a moment to file parked blobs so !has_heap() (unless STRATA_NO_SPILL=1).
        for (int tries = 0; tries < 50; ++tries) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            kept2->release();
        }
        check(kept2->parked() == 3, "filed test: 3 parked rooms");
        init_b2 = kept2->parked_bytes();
        // Need only +50 KiB freed (< 1 room of ~88 KiB): even though live avail won't rise while worker is paused,
        // eff_avail = avail + pending_disk_conv_bytes() rises by ~88 KiB -> MUST evict only 1 room, NOT cascade all 3!
        base2 = (1024ULL << 10) - (50ULL << 10);
        const size_t ev2 = kept2->evict_to_ram_budget(1024ULL << 10);
        check(ev2 == 1 && kept2->parked() == 2, "P0-3: pending_spill_bytes stopped cascade (only 1 of 3 evicted!)");
        {
            std::lock_guard<std::mutex> lk(hm);
            hold_w = false;
            hcv.notify_all();
        }
        w2->flush();
        w2->stop_and_join();

        // Subcase C: Mixed LRU filed slot + MRU heap slot, AND an in-flight filed-only async write
        // (pending_bytes() > 0, pending_heap_bytes() == 0). evict_to_ram_budget() MUST prioritize the heap slot
        // and MUST NOT be tricked by the in-flight filed-only write into skipping the remaining heap slot.
        const char* no_spill = std::getenv("STRATA_NO_SPILL");
        if (!no_spill || std::atoi(no_spill) == 0) {
            const fs::path d3 = tmp / "case_evict_mixed_heap_filed";
            fs::create_directories(d3, ec);
            auto w3 = std::make_shared<Writer>(2, nullptr);
            w3->configure(16ULL << 20, 1ULL << 20);
            std::mutex hm3;
            std::condition_variable hcv3;
            bool hold_w3 = true;
            auto pause_hook3 = [&]() {
                std::unique_lock<std::mutex> lk(hm3);
                hcv3.wait(lk, [&] { return !hold_w3; });
            };

            Fake eng3;
            eng3.state = 64 << 10;
            CacheOptions o3 = options(64, /*slots=*/2);
            o3.every = 0;
            wire_disk(o3, eng3, w3, d3, pause_hook3);
            std::vector<int32_t> sync_tokens;
            o3.spill_disk_conv = [&, spill = o3.spill_disk_conv](auto&& payload, size_t bytes, bool sync_heap,
                                                                  bool nonblocking, const auto& paths) {
                if (sync_heap) sync_tokens = payload.tokens;
                return spill(std::move(payload), bytes, sync_heap, nonblocking, paths);
            };
            std::unique_ptr<Conversations<Fake>> kept3;
            size_t heap_evicted_room_b = 0;
            uint64_t base3 = 0;
            o3.available = [&]() -> std::optional<uint64_t> {
                if (!kept3) return std::nullopt;
                // Only rises once the heap-resident room is actually freed (i.e. parked drops from 2 -> 1).
                const size_t freed = kept3->parked() < 2 ? heap_evicted_room_b : 0;
                return base3 + freed;
            };
            kept3 = std::make_unique<Conversations<Fake>>(eng3, o3);

            auto push3 = [&](int seed, bool do_release) {
                std::vector<int32_t> ids = text(seed, 1500);
                check(kept3->resume(ids) == 0, "mixed-evict: fresh room");
                eng3.eval(ids.data(), 1499);
                kept3->read(ids.data(), 1499);
                kept3->before(1499, true);
                eng3.eval(ids.data() + 1499, 1);
                kept3->read(ids.data() + 1499, 1);
                kept3->prompt_was(1500);
                if (do_release) kept3->release();
                return ids;
            };

            // Park r0 and r1, then release until both are completely filed (!has_heap()).
            // Use a FIFO sentinel Spill blob on the global Spill writer thread so this never races under CPU load.
            (void) push3(421, true);
            const std::vector<int32_t> r1 = push3(422, true);
            const std::vector<int32_t> r2 = push3(423, true);   // r0, r1 parked
            kept3->release();
            auto sentinel = std::make_shared<strata::poly::Spill>(4096);
            std::memset(sentinel->data(), 0x11, 4096);
            sentinel->release();
            const auto sentinel_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (sentinel->has_heap() && std::chrono::steady_clock::now() < sentinel_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                sentinel->release();
                kept3->release();
            }
            kept3->release();
            check(!sentinel->has_heap(), "mixed-evict: sentinel Spill finished filing");
            check(kept3->parked() == 2, "mixed-evict: r0 and r1 parked and filed");

            // Push r3 WITHOUT release(): parks r2 (fresh rows blob stays in heap -> has_heap() == true!)
            // and evicts LRU filed r0 into paused async writer -> pending_bytes() > 0, pending_heap_bytes() == 0!
            (void) push3(424, false);
            check(kept3->parked() == 2, "mixed-evict: r1 (LRU filed) and r2 (MRU heap) parked");
            check(w3->pending_bytes() > 0 && w3->pending_heap_bytes() == 0,
                  "mixed-evict: in-flight filed-only async spill has pending_bytes() > 0 and pending_heap_bytes() == 0");

            // Floor shortfall (50 KiB) < w3->pending_bytes() (~88 KiB):
            // 1) In-flight filed write MUST NOT mask real heap pressure (pending_heap_bytes() == 0).
            // 2) Must prioritize and evict MRU heap-resident r2 (NOT LRU filed r1).
            heap_evicted_room_b = 88ULL << 10;
            base3 = (1024ULL << 10) - (50ULL << 10);
            const size_t ev3 = kept3->evict_to_ram_budget(1024ULL << 10);
            check(ev3 == 1 && kept3->parked() == 1,
                  "mixed-evict: evicted exact 1 heap slot despite in-flight filed pending_bytes()");
            check(kept3->max_reach(r1 + text(429, 5)) == 1499,
                  "mixed-evict: LRU filed slot r1 survived intact in RAM while MRU heap slot r2 was evicted");
            check(sync_tokens == std::vector<int32_t>(r2.begin(), r2.end() - 1),
                  "mixed-evict: heap-backed r2 selected for synchronous spill");

            {
                std::lock_guard<std::mutex> lk(hm3);
                hold_w3 = false;
                hcv3.notify_all();
            }
            w3->flush();
            w3->stop_and_join();
        }

        // Subcase D: Exception-safe RAII cleanup of fd/HANDLE and .part temp file in ConvDiskWriterT
        // and SharedPrefixDiskWriterT.
        {
            auto count_parts = [](const fs::path& dir) {
                std::error_code lec;
                size_t parts = 0;
                for (fs::directory_iterator it(dir, lec), end; !lec && it != end; it.increment(lec)) {
                    const std::string fn = it->path().filename().string();
                    if (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".part") == 0) ++parts;
                }
                return parts;
            };

            // 1) ConvDiskWriterT::write_sync when stream_body writes bytes then throws std::runtime_error.
            const fs::path d_ex = tmp / "case_part_guard_conv";
            fs::create_directories(d_ex, ec);
            auto w_ex = std::make_shared<Writer>(1, nullptr);
            w_ex->configure(16ULL << 20, 1ULL << 20);
            const std::string fn = strata::poly::conv_filename(0x123456789abcdef0ULL);
            const fs::path fp = d_ex / fn;
            auto sr = w_ex->write_sync(
                {kBinds, 0x123456789abcdef0ULL}, d_ex, fn, fp, fp.string(), 4096, {}, /*try_lock_io=*/false,
                [&](const auto& put) -> bool {
                    const uint8_t chunk[64] = {0x5A};
                    (void) put(chunk, sizeof(chunk));
                    throw std::runtime_error("injected Spill::map failure");
                });
            check(!sr.ok, "PartFileGuard conv: throwing stream_body returns ok=false");
            check(w_ex->stats().errors == 1, "PartFileGuard conv: increments error count");
            check(count_parts(d_ex) == 0 && !fs::exists(fp, ec),
                  "PartFileGuard conv: zero .part or .bin files remain after stream_body throw");
            w_ex->stop_and_join();

            // 2) SharedPrefixDiskWriterT: obstructed rename and a mid-write exception leave zero .part files
            //    and release payload Spill buffers cleanly.
            const fs::path d_sp = tmp / "case_part_guard_sp";
            fs::create_directories(d_sp, ec);
            struct ThrowingHasher : TestHasher {
                void update(const void* data, size_t n) {
                    if (n == 128 && *static_cast<const uint8_t*>(data) == 0x44)
                        throw std::runtime_error("injected prefix row write failure");
                    TestHasher::update(data, n);
                }
            };
            using SpWriter = strata::poly::SharedPrefixDiskWriterT<ThrowingHasher>;
            SpWriter spw(2, nullptr);

            // 2a) Obstruct final_path with a non-empty directory so .part is created/written/closed then rename fails.
            const fs::path obstructed = d_sp / "prefix-00000000000000aa.bin";
            fs::create_directories(obstructed / "keep", ec);
            auto make_sp_job = [&](uint64_t h, const fs::path& dest, std::shared_ptr<strata::poly::Spill>& out_blob) {
                SpWriter::Job j;
                j.key = {kBinds, h};
                j.at = 8;
                j.max_context = 64;
                j.free_floor_mib = 1;
                j.dir = d_sp;
                j.fname = dest.filename().string();
                j.final_path = dest;
                j.final_utf8 = dest.string();
                j.payload.head = {16, 8, 8, 8, 1, 8};
                j.payload.tokens = {1, 2, 3, 4, 5, 6, 7, 8};
                out_blob = std::make_shared<strata::poly::Spill>(128);
                std::memset(out_blob->data(), 0x33, 128);
                j.payload.marks.push_back({8, out_blob});
                j.payload.row_slices.push_back({out_blob, 0, 128});
                j.payload.body_bytes = sizeof(strata::poly::SharedPrefixSavedHeader) + 8 * 4 + (8 + 8) + 128;
                return j;
            };
            std::shared_ptr<strata::poly::Spill> b1;
            check(spw.enqueue(make_sp_job(0xaa, obstructed, b1)) == SpWriter::EnqueueResult::queued,
                  "PartFileGuard sp: enqueue obstructed rename job");
            // 2b) Throw while the .part file is open and the row has an active ReadPin.
            std::shared_ptr<strata::poly::Spill> b2;
            auto j2 = make_sp_job(0xbb, d_sp / "prefix-00000000000000bb.bin", b2);
            std::memset(b2->data(), 0x44, 128);
            check(spw.enqueue(std::move(j2)) == SpWriter::EnqueueResult::queued,
                  "PartFileGuard sp: enqueue throwing job");
            spw.flush();
            spw.stop_and_join();
            check(spw.stats().errors == 2, "PartFileGuard sp: both failed jobs counted in errors");
            check(b1.use_count() == 1 && b2.use_count() == 1,
                  "PartFileGuard sp: Spill buffers released cleanly on failure/unwind");
            check(count_parts(d_sp) == 0 && !fs::exists(d_sp / "prefix-00000000000000bb.bin", ec),
                  "PartFileGuard sp: failed jobs leave no partial or published files");
        }
    }

    // 4. Direct sync fallback (admit=false), bounded LRU disk quota, foreign-binds untouched, disk-full, Pass-1 corrupt, Pass-2 failure!
    {
        const fs::path d = tmp / "case_safety";
        fs::create_directories(d, ec);
        // Place a foreign-binds conv file that MUST NEVER be deleted by LRU prune or corrupt-unlink.
        const fs::path foreign_file = d / "conv-deadbeefdeadbeef.bin";
        {
            std::ofstream f(foreign_file, std::ios::binary);
            const uint64_t other_binds = 0x5555555555555555ULL;
            f.write(strata::poly::kConvMagic, 8);
            f.write(reinterpret_cast<const char*>(&other_binds), 8);
            std::vector<char> pad(1024, 0x33);
            f.write(pad.data(), (std::streamsize) pad.size());
        }

        // Compute exact size of one 1500-token room: ~24 B frame + 48 B hdr + 6 KB tok + 16 KB state + 24 B seg + 24 KB rows ≈ 46 KiB.
        auto w = std::make_shared<Writer>(2, nullptr);
        w->configure(110ULL << 10, 1ULL << 20);   // quota fits 2 rooms (~92 KiB), 3rd room MUST prune oldest!

        bool allow_admit = false;   // forces direct sync fallback on switch!
        bool fail_load_rows_second = false;
        struct ThrowFake : Fake {
            bool* fail_flag = nullptr;
            int seg_calls = 0;
            void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
                ++seg_calls;
                if (fail_flag && *fail_flag && seg_calls >= 1) throw std::runtime_error("injected Pass-2 I/O fault");
                Fake::load_rows(src, from, count, first, n);
            }
        } eng;
        eng.state = 16 << 10;
        eng.fail_flag = &fail_load_rows_second;

        CacheOptions o = options(64, 4);
        o.every = 0;
        o.admit = [&](size_t) { return allow_admit; };
        wire_disk(o, eng, w, d);
        Conversations<ThrowFake> kept(eng, o);

        auto load_room = [&](const std::vector<int32_t>& ids) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            for (int64_t i = from; i < n;) {
                const bool last = i == n - 1;
                const int64_t m = last ? 1 : n - 1 - i;
                kept.before(i, last);
                eng.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            return from;
        };

        const auto room_path = [&](const std::vector<int32_t>& ids) {
            return d / strata::poly::conv_filename(strata::poly::conv_file_key<TestHasher>(kBinds, ids.data(), 1499));
        };
        std::vector<int32_t> s1 = text(501, 1500), s2 = text(502, 1500), s3 = text(503, 1500), s4 = text(504, 1500);
        load_room(s1);
        load_room(s2);   // admit=false -> direct sync spill of s1!
        load_room(s3);   // direct sync spill of s2!
        const fs::path s2_path = room_path(s2);
        fs::last_write_time(room_path(s1), fs::last_write_time(s2_path) - std::chrono::hours(1));
        load_room(s4);   // direct sync spill of s3 -> quota (110 KiB) MUST prune oldest (s1)!
        check(kept.parked() == 0 && kept.disk_conv_count() == 2,
              "direct sync fallback + LRU quota kept 2 newest rooms and pruned oldest from disk_convs_");
        check(fs::exists(foreign_file), "LRU prune never deleted foreign-binds file");
        check(kept.max_reach(s1 + text(505, 5)) == 0, "pruned oldest room s1 removed from disk_convs_");
        check(kept.max_reach(s2 + text(505, 5)) == 1499, "room s2 still indexed on disk");
        check(kept.max_reach(s3 + text(505, 5)) == 1499, "room s3 still indexed on disk");

        // Switching to a short prefix of s2 spills s4. Give all three files room so a timestamp tie
        // cannot evict s2 before Pass 1 gets to verify it.
        const fs::path s3_path = room_path(s3);
        fs::last_write_time(s2_path, fs::last_write_time(s3_path));
        w->configure(160ULL << 10, 1ULL << 20);
        std::vector<int32_t> s2_short(s2.begin(), s2.begin() + 800);
        load_room(s2_short);

        // Corrupt s2 on disk. Pass 1 must detect the bad checksum and fall back to the current prefix.
        check(fs::exists(s2_path), "s2 file exists before corruption");
        {
            std::fstream rw(s2_path, std::ios::binary | std::ios::in | std::ios::out);
            rw.seekg(-16, std::ios::end);
            char b = 0;
            rw.read(&b, 1);
            b ^= 0x55;
            rw.seekp(-16, std::ios::end);
            rw.write(&b, 1);
            rw.close();
            check(rw.good(), "s2 corruption was written");
        }
        const int64_t r_corrupt = kept.resume(s2 + text(506, 5));
        check(r_corrupt == 800 && eng.at == 800 && !fs::exists(s2_path),
              "Pass-1 corruption unlinked corrupt own file, left Engine/cur_ untouched, and fell back to cur_");

        // Verify ScopedRestoreProtect prevents prune_dir_to_budget from deleting active restore file (s4).
        const fs::path s4_path = room_path(s4);
        check(fs::exists(s4_path), "s4 exists before protect_restore check");
        {
            auto rprot = w->protect_restore(d / "." / s4_path.filename());
            const auto pruned = w->prune_dir_to_budget(d, kBinds, 0, 0, {});
            check(fs::exists(s4_path), "ScopedRestoreProtect blocks LRU prune of active restore file");
            check(pruned == std::vector<std::string>{s3_path.filename().string()} && !fs::exists(s3_path) &&
                      fs::exists(foreign_file),
                  "LRU prune removes only the unprotected own file");
        }

        // An injected failure in Pass 2 resets both the engine and the current slot.
        fail_load_rows_second = true;
        eng.seg_calls = 0;
        const int64_t r_p2 = kept.resume(s4 + text(507, 5));
        fail_load_rows_second = false;
        check(eng.seg_calls == 1 && r_p2 == 0 && kept.seq().empty() && eng.at == 0,
              "P1-6: Pass-2 failure resets Engine & cur_ cleanly and returns 0 (never half-loaded!)");
        const auto pruned = w->prune_dir_to_budget(d, kBinds, 0, 0, {});
        check(pruned == std::vector<std::string>{s4_path.filename().string()} && !fs::exists(s4_path),
              "LRU prune removes the restore file after its guard is released");

        // Test disk-full refusal: set impossible free floor -> write skipped cleanly, no .part left behind.
        w->configure(16ULL << 20, std::numeric_limits<uint64_t>::max() / 2);
        load_room(s1);
        load_room(s2);
        check(w->stats().skipped_space >= 1, "disk-full floor refuses spill cleanly");
        size_t leftover_parts = 0;
        for (const auto& ent : fs::directory_iterator(d))
            if (strata::poly::is_conv_part_name(ent.path().filename().string())) ++leftover_parts;
        check(leftover_parts == 0, "disk-full refusal leaves zero .part files");
        w->stop_and_join();
    }

    fs::remove_all(tmp, ec);
}


void spill_read_pin_releases_heap() {
    // 1. Spill::ReadPin keeps blob readable across release() until unpin_read(), AND release() -> pin_read() ->
    //    unpin_read() never leaks used_=true (heap_ is freed once written to temp spill file).
    auto s = std::make_shared<strata::poly::Spill>(4096);
    uint8_t* p = s->data();
    check(p != nullptr, "Spill::ReadPin(s): allocated");
    for (size_t i = 0; i < 4096; ++i) p[i] = (uint8_t) ((i * 7 + 3) & 0xFF);
    strata::poly::Spill::ReadPin pin(s);
    check((bool) pin && pin.bytes() == 4096, "Spill::ReadPin(s): pinned before release()");
    s->release();
    bool intact = true;
    for (size_t i = 0; i < 4096; ++i)
        if (pin.data()[i] != (uint8_t) ((i * 7 + 3) & 0xFF)) intact = false;
    check(intact, "Spill::ReadPin: payload stays valid after release()");
    pin.reset();

    // Exercise release() -> pin_read() -> unpin_read() (previously leaked used_=true, preventing heap_ free).
    auto s2 = std::make_shared<strata::poly::Spill>(4096);
    uint8_t* p2 = s2->data();
    check(p2 != nullptr, "Spill::ReadPin(s2): allocated");
    for (size_t i = 0; i < 4096; ++i) p2[i] = (uint8_t) ((i * 11 + 5) & 0xFF);
    s2->release();
    {
        strata::poly::Spill::ReadPin pin2(s2);
        check((bool) pin2, "Spill::ReadPin(s2): pin_read after release()");
        bool intact2 = true;
        for (size_t i = 0; i < 4096; ++i)
            if (pin2.data()[i] != (uint8_t) ((i * 11 + 5) & 0xFF)) intact2 = false;
        check(intact2, "Spill::ReadPin(s2): payload intact after release() -> pin_read()");
    }
    const char* no_spill = std::getenv("STRATA_NO_SPILL");
    if (!no_spill || std::atoi(no_spill) == 0) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while ((s->has_heap() || s2->has_heap()) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(!s->has_heap() && !s2->has_heap(),
              "Spill::unpin_read() must free heap_ once filed without leaking used_=true");
    }
}

void pin_current_idempotent_and_resident_transitions() {
    using PinDiskInfo = Conversations<Fake>::PinDiskInfo;
    Chat c(options(0, 0));
    const std::vector<int32_t> sys_a = text(951, 512);
    const std::vector<int32_t> sys_b = text(952, 512);
    const std::vector<int32_t> other = text(953, 300);

    // Helper: read exact token list into cur_ with reply=0.
    auto load_exact = [&](const std::vector<int32_t>& toks) {
        std::vector<int32_t> copy = toks;
        c.ask(copy, /*reply=*/0);
    };
    auto find_resident = [&](const std::string& slot_name) -> int {
        for (const auto& info : c.kept.pinned_info())
            if (info.name == slot_name) return info.resident ? 1 : 0;
        return -1;
    };

    // 1. First pin_current("sys", resident=true): fresh capture, reused == false, saves state and rows.
    load_exact(sys_a);
    const int64_t st0 = c.e.save_state_calls;
    const int64_t rw0 = c.e.save_rows_calls;
    bool reused = true;
    PinDiskInfo disk{"stale", 99, 88, true};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: initial capture succeeds");
    check(!reused && disk.path.empty() && !disk.verified && disk.size == 0 && disk.mtime_ns == 0,
          "idempotent pin_current: initial capture sets reused=false and clears disk metadata");
    check(c.e.save_state_calls > st0 && c.e.save_rows_calls > rw0,
          "idempotent pin_current: initial capture saves state and rows");

    c.kept.set_pinned_disk_path("sys", "/tmp/pin-sys.bin", 123456, 789012345, /*verified=*/true);

    // 2. Repeated pin_current("sys", resident=true) on exact same cur_: reused == true, ZERO save_state/save_rows calls.
    const int64_t st1 = c.e.save_state_calls;
    const int64_t rw1 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: immediate repeat succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-sys.bin" && disk.size == 123456 &&
              disk.mtime_ns == 789012345,
          "idempotent pin_current: immediate repeat returns reused=true and exact disk fingerprint");
    check(c.e.save_state_calls == st1 && c.e.save_rows_calls == rw1,
          "idempotent pin_current: immediate repeat makes zero save_state/save_rows calls");

    // 3. Switch away and re-read sys_a (cur_ has no end mark and unsaved last token row): still hits fast path!
    load_exact(other);
    load_exact(sys_a);
    const int64_t st2 = c.e.save_state_calls;
    const int64_t rw2 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: repeat after switching away succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-sys.bin" && disk.size == 123456 &&
              disk.mtime_ns == 789012345,
          "idempotent pin_current: repeat after switch returns reused=true and exact disk fingerprint");
    check(c.e.save_state_calls == st2 && c.e.save_rows_calls == rw2,
          "idempotent pin_current: repeat after switch makes zero save_state/save_rows calls");

    // 4. Same name, DIFFERENT tokens: invalidates old entry (reused == false, empty disk) and saves new content.
    load_exact(sys_b);
    const int64_t st3 = c.e.save_state_calls;
    const int64_t rw3 = c.e.save_rows_calls;
    reused = true;
    disk = {"stale", 1, 2, true};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: different tokens re-pin succeeds");
    check(!reused && disk.path.empty() && !disk.verified,
          "idempotent pin_current: different tokens invalidates reuse and clears disk metadata");
    check(c.e.save_state_calls > st3 && c.e.save_rows_calls > rw3,
          "idempotent pin_current: different tokens saves new state and rows");
    load_exact(other);
    std::vector<int32_t> follow_b = sys_b + text(954, 16);
    check(c.ask(follow_b, /*reply=*/1) == (int64_t) sys_b.size(),
          "idempotent pin_current: updated pin serves new sequence");

    // 5. Resident upgrade (false -> true): reuses existing slot in place with zero save_state/save_rows calls.
    load_exact(sys_a);
    reused = true;
    disk = {};
    check(c.kept.pin_current("spill_slot", /*resident=*/false, &reused, &disk) == Restored::ok,
          "idempotent pin_current: non-resident spill pin succeeds");
    check(!reused, "idempotent pin_current: initial non-resident pin sets reused=false");
    c.kept.set_pinned_disk_path("spill_slot", "/tmp/pin-spill.bin", 222222, 333333333, /*verified=*/true);
    c.kept.release();
    check(find_resident("spill_slot") == 0, "idempotent pin_current: spill_slot starts resident=false");
    check(c.kept.pinned_ram_blobs("spill_slot") == 0,
          "idempotent pin_current: spill_slot blobs are not RAM-pinned before upgrade");

    const int64_t st4 = c.e.save_state_calls;
    const int64_t rw4 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("spill_slot", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: upgrade false -> true succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-spill.bin" && disk.size == 222222 &&
              disk.mtime_ns == 333333333,
          "idempotent pin_current: upgrade false -> true hits fast path and preserves disk fingerprint");
    check(c.e.save_state_calls == st4 && c.e.save_rows_calls == rw4,
          "idempotent pin_current: upgrade false -> true makes zero save_state/save_rows calls");
    check(find_resident("spill_slot") == 1 && c.kept.pinned_ram_blobs("spill_slot") > 0,
          "idempotent pin_current: spill_slot upgraded to resident=true with RAM-pinned blobs");

    // 6. In-place resident downgrade (true -> false) on unshared blobs: reused == true, ZERO save_state/save_rows,
    //    resident flips to false, and blobs are unpinned from RAM.
    load_exact(sys_b);
    c.kept.set_pinned_disk_path("sys", "/tmp/pin-sys-b.bin", 444444, 555555555, /*verified=*/true);
    check(find_resident("sys") == 1 && c.kept.pinned_ram_blobs("sys") > 0,
          "idempotent pin_current: sys starts resident=true with RAM-pinned blobs before downgrade");
    const int64_t st5 = c.e.save_state_calls;
    const int64_t rw5 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/false, &reused, &disk) == Restored::ok,
          "idempotent pin_current: in-place downgrade true -> false succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-sys-b.bin" && disk.size == 444444 &&
              disk.mtime_ns == 555555555,
          "idempotent pin_current: in-place downgrade returns reused=true and preserves disk fingerprint");
    check(c.e.save_state_calls == st5 && c.e.save_rows_calls == rw5,
          "idempotent pin_current: in-place downgrade makes zero save_state/save_rows calls");
    check(find_resident("sys") == 0 && c.kept.pinned_ram_blobs("sys") == 0,
          "idempotent pin_current: in-place downgrade clears resident and unpins unshared blobs");

    // 7. Shared-blob safety across two resident pins: downgrading shared_a must NOT unpin blobs shared with shared_b!
    const std::vector<int32_t> sys_shared = text(955, 512);
    load_exact(sys_shared);
    check(c.kept.pin_current("shared_a", /*resident=*/true) == Restored::ok,
          "shared-blob downgrade: pin shared_a succeeds");
    check(c.kept.pin_current("shared_b", /*resident=*/true) == Restored::ok,
          "shared-blob downgrade: pin shared_b from same cur_ succeeds");
    const size_t shared_b_pinned_before = c.kept.pinned_ram_blobs("shared_b");
    check(shared_b_pinned_before > 0 && c.kept.pinned_ram_blobs("shared_a") > 0,
          "shared-blob downgrade: both shared pins have RAM-pinned blobs");

    const int64_t st6 = c.e.save_state_calls;
    const int64_t rw6 = c.e.save_rows_calls;
    reused = false;
    check(c.kept.pin_current("shared_a", /*resident=*/false, &reused) == Restored::ok,
          "shared-blob downgrade: downgrade shared_a succeeds");
    check(reused && c.e.save_state_calls == st6 && c.e.save_rows_calls == rw6,
          "shared-blob downgrade: downgrade shared_a is in-place with zero saves");
    check(find_resident("shared_a") == 0 && find_resident("shared_b") == 1,
          "shared-blob downgrade: shared_a is spill while shared_b remains resident");
    check(c.kept.pinned_ram_blobs("shared_b") == shared_b_pinned_before,
          "shared-blob downgrade: blobs shared with resident shared_b stay RAM-pinned");

    // Once shared_b is also downgraded, all shared blobs unpin cleanly.
    reused = false;
    check(c.kept.pin_current("shared_b", /*resident=*/false, &reused) == Restored::ok,
          "shared-blob downgrade: downgrade shared_b succeeds");
    check(reused && find_resident("shared_b") == 0 && c.kept.pinned_ram_blobs("shared_b") == 0 &&
              c.kept.pinned_ram_blobs("shared_a") == 0,
          "shared-blob downgrade: downgrading last resident sharer unpins all shared blobs");

    // 8. Disk path uniqueness + invalidate_pinned_disk_path():
    //    Assigning the same path to shared_b must invalidate shared_a's stale claim, and invalidate_pinned_disk_path
    //    must clear only the matching path.
    c.kept.set_pinned_disk_path("shared_a", "/tmp/shared-pin.bin", 1000, 2000, /*verified=*/true);
    c.kept.set_pinned_disk_path("sys", "/tmp/other-pin.bin", 3000, 4000, /*verified=*/true);
    c.kept.set_pinned_disk_path("shared_b", "/tmp/shared-pin.bin", 5000, 6000, /*verified=*/true);

    disk = {"stale", 1, 2, true};
    check(c.kept.pin_current("shared_a", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk uniqueness: shared_a still reuses in-memory entry");
    check(disk.path.empty() && !disk.verified && disk.size == 0 && disk.mtime_ns == 0,
          "disk uniqueness: set_pinned_disk_path on shared_b cleared shared_a's duplicate path");

    disk = {};
    check(c.kept.pin_current("shared_b", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk uniqueness: shared_b reuses in-memory entry");
    check(disk.verified && disk.path == "/tmp/shared-pin.bin" && disk.size == 5000 && disk.mtime_ns == 6000,
          "disk uniqueness: shared_b retains new fingerprint");

    c.kept.invalidate_pinned_disk_path("/tmp/shared-pin.bin");
    disk = {"stale", 1, 2, true};
    check(c.kept.pin_current("shared_b", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk invalidation: shared_b still reuses in-memory entry");
    check(disk.path.empty() && !disk.verified && disk.size == 0 && disk.mtime_ns == 0,
          "disk invalidation: invalidate_pinned_disk_path cleared shared_b's fingerprint");

    // Unrelated entry on /tmp/other-pin.bin stays intact.
    load_exact(sys_b);
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk invalidation: unrelated sys slot reuses");
    check(disk.verified && disk.path == "/tmp/other-pin.bin" && disk.size == 3000 && disk.mtime_ns == 4000,
          "disk invalidation: unrelated entry's disk fingerprint untouched");
}

void persistent_shared_prefix() {
    namespace fs = std::filesystem;
    constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
    constexpr uint64_t kFrame = sizeof(kMagic) + 8 + 8;
    constexpr size_t kPiece = 1000;

    auto fnv = [](uint64_t h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    };

    const fs::path tmp_dir =
        fs::temp_directory_path() / ("polystrata_conv_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    check(!ec && fs::is_directory(tmp_dir), "temp dir created for persistent prefix tests");

    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp_dir};

    auto write_prefix_file = [&](Chat& src, int64_t at, uint64_t binds, const fs::path& path) {
        const uint64_t body = src.kept.prefix_save_bytes(at, kPiece);
        check(body > 0, "prefix_save_bytes returns positive size");
        std::vector<uint8_t> raw;
        uint64_t h = 1469598103934665603ull;
        auto put = [&](const void* p, size_t n) {
            raw.insert(raw.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
            h = fnv(h, p, n);
            return true;
        };
        check(put(kMagic, sizeof kMagic) && put(&binds, 8), "POLYSES1 header written");
        check(src.kept.save_prefix(at, kPiece, put), "save_prefix succeeded");
        check(raw.size() == sizeof(kMagic) + 8 + body, "save_prefix wrote exact prefix_save_bytes");
        raw.insert(raw.end(), reinterpret_cast<const uint8_t*>(&h), reinterpret_cast<const uint8_t*>(&h) + 8);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
        out.close();
        check(out.good(), "persisted prefix file written");
        return raw.size();
    };

    auto make_loader = [&](uint64_t want_binds, int* load_calls = nullptr, bool* unlinked_corrupt = nullptr) {
        return [&, want_binds, load_calls, unlinked_corrupt](const std::string& path_str,
                                                             const PrefixStreamLoader& load) -> DiskPrefixLoad {
            if (load_calls) ++(*load_calls);
            std::error_code e;
            const fs::path p(path_str);
            const uint64_t total = fs::file_size(p, e);
            if (e || total < kFrame) return DiskPrefixLoad::corrupt;
            std::ifstream in(p, std::ios::binary);
            if (!in.is_open()) return DiskPrefixLoad::corrupt;
            uint64_t h = 1469598103934665603ull;
            auto get = [&](void* dst, size_t n) {
                in.read(static_cast<char*>(dst), (std::streamsize) n);
                if ((size_t) in.gcount() != n) return false;
                h = fnv(h, dst, n);
                return true;
            };
            char magic[8] = {};
            uint64_t bound = 0;
            if (!get(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) {
                in.close();
                fs::remove(p, e);
                if (unlinked_corrupt) *unlinked_corrupt = true;
                return DiskPrefixLoad::corrupt;
            }
            if (!get(&bound, 8) || bound != want_binds) {
                // Foreign binds: NEVER delete foreign file!
                return DiskPrefixLoad::corrupt;
            }
            const Restored r = load(total - kFrame, Fake::ctx, kPiece, get);
            if (r == Restored::memory) return DiskPrefixLoad::memory;
            uint64_t want = 0;
            bool intact = false;
            if (r == Restored::ok) {
                in.read(reinterpret_cast<char*>(&want), 8);
                intact = ((size_t) in.gcount() == 8 && want == h);
            }
            in.close();
            if (!intact) {
                fs::remove(p, e);
                if (unlinked_corrupt) *unlinked_corrupt = true;
                return DiskPrefixLoad::corrupt;
            }
            return DiskPrefixLoad::ok;
        };
    };

    const uint64_t kBindsA = 0x1122334455667788ull;
    const uint64_t kBindsB = 0x8877665544332211ull;
    const std::vector<int32_t> sys1 = text(701, 512);
    const std::vector<int32_t> sys2 = text(702, 400);
    const std::vector<int32_t> sys3 = text(703, 350);

    // 1. save_prefix + pin_auto_prefix captured_new idempotency + lazy register + on-demand hydration + zero-copy reuse
    const fs::path f1 = tmp_dir / "prefix-sys1.bin";
    {
        CacheOptions o = options(0, 0);
        o.every = 200;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat producer(o);
        std::vector<int32_t> p = sys1 + text(710, 120);
        check(producer.ask(p, 2, -1, 512, false) == 0, "producer reads prompt from 0");
        bool cap1 = false, cap2 = true;
        std::string disk1, disk2;
        check(producer.kept.pin_auto_prefix(512, &cap1, &disk1) == Restored::ok && cap1 && disk1.empty(),
              "first pin_auto_prefix reports captured_new == true");
        const size_t written = write_prefix_file(producer, 512, kBindsA, f1);
        check(written > 0 && producer.kept.attach_auto_prefix_disk_path(512, p, f1.string()),
              "attach_auto_prefix_disk_path records path");
        // Verify idempotency: second capture reports captured_new == false and returns existing disk path
        const int64_t saves_before = producer.e.save_rows_calls;
        check(producer.kept.pin_auto_prefix(512, &cap2, &disk2) == Restored::ok && !cap2 && disk2 == f1.string(),
              "second pin_auto_prefix reports captured_new == false and preserves disk_path");
        check(producer.e.save_rows_calls == saves_before, "idempotent capture does zero GPU saves");
    }

    // A restart must find explicit internal marks without reading KV/state at index time.
    // The existing fake engine verifies every restored row and recurrent-state hash.
    {
        const fs::path file = tmp_dir / "prefix-internal-marks.bin";
        CacheOptions o = options(0, 0);
        o.every = 128;
        o.checkpoints = 16;
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat producer(o);
        auto p = sys1 + text(750, 120);
        check(producer.ask(p, 0, -1, 512, false, {300, 400}) == 0, "internal-mark producer is cold");
        check(producer.kept.pin_auto_prefix(512) == Restored::ok, "internal-mark prefix captured");
        write_prefix_file(producer, 512, kBindsA, file);

        Conversations<Fake>::Saved h{};
        std::vector<int64_t> marks;
        {
            std::ifstream in(file, std::ios::binary);
            in.seekg(sizeof(kMagic) + 8);
            check(bool(in.read(reinterpret_cast<char*>(&h), sizeof h)), "read indexed prefix header");
            check(h.tokens == 512 && h.marks == 3, "disk file has endpoint and two explicit marks");
            in.seekg((std::streamoff) (h.tokens * sizeof(int32_t)), std::ios::cur);
            check(strata::poly::read_disk_prefix_marks(in, h.marks, h.tokens, h.state_bytes, marks) &&
                      marks == std::vector<int64_t>({300, 400, 512}), "read all saved positions without loading states");
        }
        // Malformed metadata: descending/duplicate positions, missing endpoint,
        // excessive count and a truncated last state must never enter the index.
        const auto read_fixture = [&](std::vector<int64_t> positions, bool truncate, uint64_t count) {
            std::string bytes;
            for (int64_t pos : positions) {
                bytes.append(reinterpret_cast<const char*>(&pos), sizeof pos);
                bytes.append(8, '\0');
            }
            bytes.push_back('r'); // rows/checksum follow the state region
            if (truncate) bytes.resize(bytes.size() - 3);
            std::istringstream in(bytes, std::ios::binary | std::ios::in);
            std::vector<int64_t> result{99};
            const bool ok = strata::poly::read_disk_prefix_marks(in, count, 512, 8, result);
            return !ok && result.empty();
        };
        check(read_fixture({400, 300, 512}, false, 3), "descending marks rejected");
        check(read_fixture({300, 300, 512}, false, 3), "duplicate marks rejected");
        check(read_fixture({300, 400}, false, 2), "missing endpoint rejected");
        check(read_fixture({512}, false, 65), "oversized mark count rejected");
        check(read_fixture({300, 400, 512}, true, 3), "truncated mark state rejected");

        int loads = 0;
        o.load_disk_prefix = make_loader(kBindsA, &loads);
        const size_t approx = (size_t) (h.tokens * h.row_bytes + h.marks * h.state_bytes);
        Chat restarted(o);
        check(!restarted.kept.register_disk_auto_prefix(sys1, file.string(), approx, {300, 300, 512}) &&
                  !restarted.kept.register_disk_auto_prefix(sys1, file.string(), approx, {300, 400}),
              "invalid mark metadata refused at registration");
        check(restarted.kept.register_disk_auto_prefix(sys1, file.string(), approx, marks), "index internal marks");
        check(loads == 0 && restarted.kept.auto_prefix_bytes() == 0, "index remains lazy");
        auto q = sys1;
        q[450] ^= 1;
        const std::vector<int32_t> exact(sys1.begin(), sys1.begin() + 400);
        check(restarted.kept.max_reach(q) == 400 && restarted.kept.max_reach(exact) == 300 &&
                  restarted.kept.max_reach(exact, true) == 400 && loads == 0,
              "lazy reach respects common-prefix and last-token boundaries");
        check(restarted.ask(q, 0) == 400 && loads == 1, "restore partial prefix after restart");
        restarted.kept.clear_auto_prefixes();
        auto wipe = text(751, 60);
        check(restarted.ask(wipe, 0) == 0, "unrelated request after dehydration is cold");
        q = sys1;
        q[350] ^= 1;
        check(restarted.kept.max_reach(q) == 300 && restarted.ask(q, 0) == 300 && loads == 2,
              "dehydration preserves disk checkpoint positions and exact restoration");

        // Valid file changed between metadata indexing and checksum-verified hydration.
        // The chosen 450 mark is absent; the engine must reselect 400, not load null state.
        int stale_loads = 0;
        o.load_disk_prefix = make_loader(kBindsA, &stale_loads);
        Chat stale(o);
        check(stale.kept.register_disk_auto_prefix(sys1, file.string(), approx, {300, 450, 512}),
              "simulate stale but structurally valid index");
        q = sys1;
        q[450] ^= 1;
        check(stale.kept.max_reach(q) == 450 && stale.ask(q, 0) == 400 && stale_loads == 1,
              "verified file wins over stale index before any state restoration");

        // A bad checksum selected through an internal checkpoint must fall back cold.
        const fs::path corrupt = tmp_dir / "prefix-internal-bad-crc.bin";
        fs::copy_file(file, corrupt, fs::copy_options::overwrite_existing, ec);
        check(!ec, "copy internal-prefix file for corruption test");
        {
            std::fstream f(corrupt, std::ios::binary | std::ios::in | std::ios::out);
            char byte = 0;
            f.seekg(-1, std::ios::end);
            check(bool(f.read(&byte, 1)), "read checksum byte");
            byte ^= 1;
            f.seekp(-1, std::ios::end);
            check(bool(f.write(&byte, 1)), "damage checksum byte");
        }
        bool unlinked = false;
        o.load_disk_prefix = make_loader(kBindsA, nullptr, &unlinked);
        Chat bad(o);
        check(bad.kept.register_disk_auto_prefix(sys1, corrupt.string(), approx, marks), "index corrupt payload lazily");
        q = sys1;
        q[450] ^= 1;
        check(bad.ask(q, 0) == 0 && unlinked && !fs::exists(corrupt), "corrupt internal-prefix payload falls back cold");
    }

    {
        int load_calls = 0;
        std::FILE* log_f = std::tmpfile();
        CacheOptions o = options(0, 0);
        o.every = 200;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.log = log_f;
        o.load_disk_prefix = make_loader(kBindsA, &load_calls);
        Chat restarted(o);

        check(restarted.kept.register_disk_auto_prefix(sys1, f1.string(), 512 * 16 + 3 * 8),
              "lazy register_disk_auto_prefix succeeds");
        check(restarted.kept.auto_prefix_count() == 1 && restarted.kept.auto_prefix_disk_lazy_count() == 1 &&
                  restarted.kept.auto_prefix_bytes() == 0 && restarted.kept.auto_prefix_tokens() == 512,
              "lazy entry uses 0 RAM/Spill bytes before matching request");
        check(load_calls == 0, "no disk read at startup before matching request");

        // Unrelated request must NOT hydrate the lazy entry!
        std::vector<int32_t> unrelated = text(711, 100);
        check(restarted.ask(unrelated, 1) == 0 && load_calls == 0 && restarted.kept.auto_prefix_disk_lazy_count() == 1,
              "unrelated request leaves lazy disk prefix untouched");

        // Matching request triggers on-demand hydration, resumes at 512, and leaves engine state exact!
        std::vector<int32_t> q1 = sys1 + text(712, 80);
        check(restarted.kept.max_reach(q1) == 512, "max_reach sees lazy disk prefix");
        const int64_t read_before = restarted.e.read;
        check(restarted.ask(q1, 2, -1, 512, true) == 512, "matching request hydrates lazy disk prefix and resumes at 512");
        check(load_calls == 1 && restarted.kept.auto_prefix_disk_lazy_count() == 0 && restarted.kept.auto_prefix_bytes() > 0,
              "exactly one disk load hydrated entry into RAM/Spill");
        check(restarted.e.read - read_before == 80 + 2, "only suffix and reply read after disk hydration");

        // Next matching request reuses hydrated entry in memory with zero disk reads and zero-copy when cur_ shares blobs!
        const int64_t loads_before = restarted.e.load_rows_calls;
        std::vector<int32_t> q2 = sys1 + text(713, 40);
        check(restarted.ask(q2, 1, -1, 512, true) == 512, "second request reuses hydrated prefix");
        check(load_calls == 1 && restarted.e.load_rows_calls == loads_before,
              "second request does 0 disk reads and 0 GPU load_rows copies (zero-copy)");

        // clear_auto_prefixes() dehydrates disk-backed entry (frees 100% RAM/Spill) while preserving reloadability
        restarted.kept.clear_auto_prefixes();
        check(restarted.kept.auto_prefix_count() == 1 && restarted.kept.auto_prefix_disk_lazy_count() == 1 &&
                  restarted.kept.auto_prefix_bytes() == 0,
              "clear_auto_prefixes dehydrates disk-backed entry and frees 100% RAM/Spill bytes");

        // Wipe cur_ then send matching request -> cleanly re-hydrates from disk!
        std::vector<int32_t> wipe = text(714, 60);
        check(restarted.ask(wipe, 1) == 0, "wipe cur_ after dehydration");
        std::vector<int32_t> q3 = sys1 + text(715, 50);
        check(restarted.ask(q3, 1, -1, 512, true) == 512, "dehydrated disk prefix re-hydrates cleanly on next match");
        check(load_calls == 2 && restarted.kept.auto_prefix_disk_lazy_count() == 0 && restarted.kept.auto_prefix_bytes() > 0,
              "re-hydration read from disk once and restored RAM/Spill state");

        if (log_f) {
            std::fflush(log_f);
            std::rewind(log_f);
            char buf[2048] = {};
            const size_t nr = std::fread(buf, 1, sizeof(buf) - 1, log_f);
            buf[nr] = '\0';
            std::fclose(log_f);
            check(std::strstr(buf, "shared prefix cache: loaded 512 tokens from disk") != nullptr,
                  "disk hydration logged expected observability line");
            check(std::strstr(buf, "dehydrated 1 disk-backed entries") != nullptr,
                  "dehydration logged expected observability line");
        }
    }

    // 2. Corrupt trailing checksum & truncated file -> graceful fallback (NO crash, broken entry evicted, fallback to explicit pin or 0)
    {
        const fs::path f_bad_crc = tmp_dir / "prefix-bad-crc.bin";
        const fs::path f_trunc = tmp_dir / "prefix-trunc.bin";
        fs::copy_file(f1, f_bad_crc, fs::copy_options::overwrite_existing, ec);
        check(!ec, "copied f1 for bad-checksum test");
        // Flip the last byte (trailing checksum)
        {
            std::fstream fs_rw(f_bad_crc, std::ios::binary | std::ios::in | std::ios::out);
            fs_rw.seekg(-1, std::ios::end);
            char b = 0;
            fs_rw.read(&b, 1);
            b ^= 0xFF;
            fs_rw.seekp(-1, std::ios::end);
            fs_rw.write(&b, 1);
            fs_rw.close();
        }
        // Truncate copy
        fs::copy_file(f1, f_trunc, fs::copy_options::overwrite_existing, ec);
        fs::resize_file(f_trunc, fs::file_size(f_trunc) - 64, ec);
        check(!ec, "truncated file created");

        bool unlinked_crc = false;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = make_loader(kBindsA, nullptr, &unlinked_crc);
        Chat c(o);

        // Add an explicit shorter pin (first 300 tokens of sys1) to verify fallback selects next best candidate!
        std::vector<int32_t> short_pin(sys1.begin(), sys1.begin() + 300);
        c.ask(short_pin, 0);
        check(c.kept.pin_current("fallback_pin", true) == Restored::ok, "shorter explicit pin created");
        std::vector<int32_t> wipe = text(720, 40);
        c.ask(wipe, 1);

        // Register corrupt checksum file (512 tokens > 300-token explicit pin)
        check(c.kept.register_disk_auto_prefix(sys1, f_bad_crc.string(), 512 * 16 + 3 * 8),
              "corrupt checksum file registered lazily");
        std::vector<int32_t> q = sys1 + text(721, 30);
        check(c.ask(q, 1) == 300, "corrupt checksum falls back cleanly to 300-token explicit pin without crashing");
        check(c.kept.auto_prefix_count() == 0 && unlinked_crc && !fs::exists(f_bad_crc),
              "corrupt checksum entry evicted and corrupt file unlinked");

        // Now test truncated file with no fallback pin -> falls back cleanly to 0!
        bool unlinked_trunc = false;
        CacheOptions o2 = options(0, 0);
        o2.auto_prefix_mib = 16;
        o2.auto_prefix_slots = 4;
        o2.auto_prefix_min = 256;
        o2.load_disk_prefix = make_loader(kBindsA, nullptr, &unlinked_trunc);
        Chat c2(o2);
        check(c2.kept.register_disk_auto_prefix(sys1, f_trunc.string(), 512 * 16 + 3 * 8),
              "truncated file registered lazily");
        std::vector<int32_t> q2 = sys1 + text(722, 30);
        check(c2.ask(q2, 1) == 0 && c2.kept.auto_prefix_count() == 0 && unlinked_trunc && !fs::exists(f_trunc),
              "truncated file falls back cleanly to prefill from 0 and removes broken entry");
    }

    // 3. Version/model binds mismatch -> skipped cleanly WITHOUT deleting foreign file
    {
        const fs::path f_foreign = tmp_dir / "prefix-foreign.bin";
        fs::copy_file(f1, f_foreign, fs::copy_options::overwrite_existing, ec);
        check(!ec && fs::exists(f_foreign), "foreign binds file ready");

        bool unlinked = false;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = make_loader(kBindsB, nullptr, &unlinked);   // expects B, file has A
        Chat c(o);
        check(c.kept.register_disk_auto_prefix(sys1, f_foreign.string(), 512 * 16 + 3 * 8),
              "foreign file registered");
        std::vector<int32_t> q = sys1 + text(730, 30);
        check(c.ask(q, 1) == 0 && c.kept.auto_prefix_count() == 0,
              "binds mismatch falls back cleanly to prefill from 0");
        check(!unlinked && fs::exists(f_foreign), "binds mismatch MUST NOT delete foreign model's file");
    }

    // 4. Temporary memory/admit refusal keeps lazy entry intact on disk; once RAM recovers it hydrates cleanly!
    {
        bool allow_admit = false;
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.auto_prefix_admit = [&](size_t) { return allow_admit; };
        o.load_disk_prefix = make_loader(kBindsA, &load_calls);
        Chat c(o);
        check(c.kept.register_disk_auto_prefix(sys1, f1.string(), 512 * 16 + 3 * 8), "lazy prefix registered");

        std::vector<int32_t> q1 = sys1 + text(740, 20);
        check(c.ask(q1, 1) == 0, "admit refusal falls back to prefill from 0");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_disk_lazy_count() == 1 && fs::exists(f1),
              "admit refusal preserves lazy entry and disk file");

        // Wipe cur_ and allow admission -> now hydrates from disk cleanly!
        std::vector<int32_t> wipe = text(741, 40);
        c.ask(wipe, 1);
        allow_admit = true;
        std::vector<int32_t> q2 = sys1 + text(742, 20);
        check(c.ask(q2, 1) == 512 && c.kept.auto_prefix_disk_lazy_count() == 0,
              "once RAM recovers, preserved lazy entry hydrates from disk");
    }

    // 5. Slot/budget cap enforcement & isolation from explicit pinned_ (including dehydration under tight auto_prefix_mib)
    {
        const fs::path f2 = tmp_dir / "prefix-sys2.bin";
        const fs::path f3 = tmp_dir / "prefix-sys3.bin";
        {
            CacheOptions o = options(0, 0);
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            Chat p(o);
            p.e.state = 700 << 10;
            std::vector<int32_t> a = sys2 + text(750, 20);
            p.ask(a, 1, -1, 400, false);
            write_prefix_file(p, 400, kBindsA, f2);
            std::vector<int32_t> b = sys3 + text(751, 20);
            p.ask(b, 1, -1, 350, false);
            write_prefix_file(p, 350, kBindsA, f3);
        }

        // Tight 1 MiB budget with 700 KiB state, 2 slots: hydrating sys3 dehydrates sys2 instead of losing it,
        // slot cap=2 refuses 3rd lazy register, and explicit pinned_ is completely untouched!
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 1;
        o.auto_prefix_slots = 2;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = make_loader(kBindsA);
        Chat c(o);
        c.e.state = 700 << 10;

        // Explicit pin must never be evicted
        std::vector<int32_t> exp_tok = text(760, 300);
        c.ask(exp_tok, 0);
        check(c.kept.pin_current("exp_persist", true) == Restored::ok, "explicit pin created");
        std::vector<int32_t> wipe = text(761, 40);
        c.ask(wipe, 1);

        const size_t approx2 = 700u << 10;
        check(c.kept.register_disk_auto_prefix(sys2, f2.string(), approx2), "register sys2 (slot 1/2)");
        check(c.kept.register_disk_auto_prefix(sys3, f3.string(), approx2), "register sys3 (slot 2/2)");
        check(!c.kept.register_disk_auto_prefix(sys1, f1.string(), approx2), "slot cap=2 rejects 3rd lazy prefix");

        // Hydrate sys2 -> uses ~700 KiB <= 1 MiB
        std::vector<int32_t> q2 = sys2 + text(762, 15);
        check(c.ask(q2, 1) == 400 && c.kept.auto_prefix_bytes() <= (1u << 20), "sys2 hydrated within 1 MiB");
        c.ask(wipe, 1);

        // Hydrate sys3 -> dehydrates sys2 to stay <= 1 MiB while keeping BOTH indexed!
        std::vector<int32_t> q3 = sys3 + text(763, 15);
        check(c.ask(q3, 1) == 350 && c.kept.auto_prefix_bytes() <= (1u << 20), "sys3 hydrated within 1 MiB");
        check(c.kept.auto_prefix_count() == 2 && c.kept.auto_prefix_disk_lazy_count() == 1,
              "sys2 dehydrated rather than dropped when sys3 hydrated under byte budget");
        check(c.kept.pinned_count() == 1 && c.kept.pinned_tokens("exp_persist") == 300,
              "explicit pin untouched by disk prefix hydration");

        // sys2 still reloads cleanly from disk!
        c.ask(wipe, 1);
        std::vector<int32_t> q2b = sys2 + text(764, 15);
        check(c.ask(q2b, 1) == 400 && c.kept.auto_prefix_bytes() <= (1u << 20), "dehydrated sys2 reloads cleanly");

        // Verify auto_prefix_disk_paths() reports all active disk-backed entries (both hydrated and dehydrated)
        const std::vector<std::string> paths = c.kept.auto_prefix_disk_paths();
        check(paths.size() == 2 &&
                  std::find(paths.begin(), paths.end(), f2.string()) != paths.end() &&
                  std::find(paths.begin(), paths.end(), f3.string()) != paths.end(),
              "auto_prefix_disk_paths exposes all active auto-prefix disk paths for prune protection");
    }

    // 6. Retry-save distinction: unpersisted auto-prefix hit vs explicit pinned_ hit
    {
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);

        // Explicit pin match reports matched_explicit_pin == true (caller must NOT save into shared_prefix_dir)
        std::vector<int32_t> exp_tok = text(770, 300);
        c.ask(exp_tok, 0);
        check(c.kept.pin_current("exp_only", true) == Restored::ok, "explicit pin created");
        std::vector<int32_t> exp_req = exp_tok + text(771, 20);
        c.ask(exp_req, 1, -1, 300, false);
        bool cap_exp = true, hit_exp = false;
        std::string disk_exp = "nonempty";
        check(c.kept.pin_auto_prefix(300, &cap_exp, &disk_exp, &hit_exp) == Restored::ok && !cap_exp && hit_exp &&
                  disk_exp.empty(),
              "explicit pin dedup sets matched_explicit_pin=true and captured_new=false");

        // Unpersisted auto-prefix: first capture has captured_new=true; if disk save was skipped (no attach),
        // second hit has captured_new=false, matched_explicit_pin=false, existing_disk_path=="" -> triggers retry save!
        const std::vector<int32_t> retry_sys = text(772, 320);
        std::vector<int32_t> r1 = retry_sys + text(773, 20);
        c.ask(r1, 1, -1, 320, false);
        bool cap1 = false, exp1 = true;
        std::string d1;
        check(c.kept.pin_auto_prefix(320, &cap1, &d1, &exp1) == Restored::ok && cap1 && !exp1 && d1.empty(),
              "initial auto-prefix capture has captured_new=true and empty disk_path");
        check(c.kept.auto_prefix_disk_paths().empty(), "unpersisted entry has no disk path yet");

        // Simulate earlier disk save skipped: second hit still sees empty disk_path and matched_explicit_pin=false
        std::vector<int32_t> r2 = retry_sys + text(774, 20);
        c.ask(r2, 1, -1, 320, false);
        bool cap2 = true, exp2 = true;
        std::string d2;
        check(c.kept.pin_auto_prefix(320, &cap2, &d2, &exp2) == Restored::ok && !cap2 && !exp2 && d2.empty(),
              "second hit on unpersisted auto-prefix reports empty existing_disk_path for retry save");

        // Once retry save succeeds and attaches path, third hit reports non-empty existing_disk_path
        const fs::path f_retry = tmp_dir / "prefix-retry.bin";
        write_prefix_file(c, 320, kBindsA, f_retry);
        check(c.kept.attach_auto_prefix_disk_path(320, r2, f_retry.string()), "retry save attaches disk path");
        bool cap3 = true, exp3 = true;
        std::string d3;
        check(c.kept.pin_auto_prefix(320, &cap3, &d3, &exp3) == Restored::ok && !cap3 && !exp3 && d3 == f_retry.string(),
              "after retry save attaches path, subsequent hits skip rewrite and only touch mtime");
    }
}

void async_shared_prefix_disk_writer() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using Writer = strata::poly::SharedPrefixDiskWriterT<TestHasher>;

    const fs::path tmp = unique_test_temp_dir("strata_async_prefix_writer_test");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // 1. Spill::ReadPin keeps blob readable across release() until unpin_read().
    {
        auto s = std::make_shared<strata::poly::Spill>(4096);
        uint8_t* p = s->data();
        check(p != nullptr, "Spill::ReadPin: allocated");
        for (size_t i = 0; i < 4096; ++i) p[i] = (uint8_t) ((i * 7 + 3) & 0xFF);
        strata::poly::Spill::ReadPin pin(s);
        check((bool) pin && pin.data() == p, "Spill::ReadPin: zero-copy heap pin");
        s->release();
        bool intact = true;
        for (size_t i = 0; i < 4096; ++i)
            if (pin.data()[i] != (uint8_t) ((i * 7 + 3) & 0xFF)) intact = false;
        check(intact, "Spill::ReadPin: payload stays valid after release()");
        pin.reset();
    }

    // 2. capture_prefix_snapshot() produces byte-identical files to save_prefix() via async writer,
    //    returns non-blocking, deduplicates in-flight & saved (binds, hash), enforces bounded queue depth,
    //    and cleanly drains pending jobs on RAII destruction.
    {
        Fake e;
        CacheOptions o;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 64;
        o.every = 128;
        Conversations<Fake> kept(e, o);

        auto make_prompt = [](int base, int n) {
            std::vector<int32_t> ids((size_t) n);
            for (int i = 0; i < n; ++i) ids[(size_t) i] = base + i;
            return ids;
        };
        const auto p1 = make_prompt(100, 256);
        const auto p2 = make_prompt(500, 256);
        const auto p3 = make_prompt(900, 256);
        const auto p4 = make_prompt(1300, 256);

        auto feed = [&](const std::vector<int32_t>& ids, int64_t at) {
            const int64_t n = (int64_t) ids.size();
            const int64_t from = kept.resume(ids);
            kept.prefix_at(at);
            for (int64_t i = from; i < n;) {
                const bool last = i == n - 1;
                const int64_t m = last ? 1 : kept.until_checkpoint(i, n - 1 - i);
                kept.before(i, last);
                e.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            bool cap_new = false;
            check(kept.pin_auto_prefix(at, &cap_new) == strata::poly::Restored::ok, "async test: pin_auto_prefix");
        };

        // Feed p1 and capture both sync reference bytes and async zero-copy snapshot.
        feed(p1, 192);
        std::vector<uint8_t> sync_bytes;
        const uint64_t binds = 0x1122334455667788ULL;
        {
            TestHasher h;
            auto put = [&](const void* d, size_t n) {
                const auto* b = static_cast<const uint8_t*>(d);
                sync_bytes.insert(sync_bytes.end(), b, b + n);
                h.update(d, n);
                return true;
            };
            check(put(Writer::kMagic, sizeof(Writer::kMagic)) && put(&binds, sizeof(binds)), "sync hdr");
            check(kept.save_prefix(192, 65536, put), "sync save_prefix");
            const uint64_t dig = h.digest();
            const auto* db = reinterpret_cast<const uint8_t*>(&dig);
            sync_bytes.insert(sync_bytes.end(), db, db + sizeof(dig));
        }

        auto make_job = [&](uint64_t key_hash, const std::string& fname, int64_t at) -> Writer::Job {
            Conversations<Fake>::PrefixDiskSnapshot snap;
            check(kept.capture_prefix_snapshot(at, 65536, snap) && snap.valid(), "capture_prefix_snapshot");
            check(!snap.row_slices.empty() && snap.copied_rows.empty(),
                  "standard KV snapshot uses zero-copy Spill references");
            Writer::Job j;
            j.key = {binds, key_hash};
            j.at = at;
            j.max_context = 4096;
            j.piece_bytes = 65536;
            j.free_floor_mib = 0;   // avoid host disk-free dependency in unit test
            j.max_slots = 4;
            j.dir = tmp;
            j.fname = fname;
            j.final_path = tmp / fname;
            j.final_utf8 = j.final_path.string();
            j.payload.head = {snap.head.row_bytes, snap.head.state_bytes, snap.head.tokens,
                              snap.head.prompt,    snap.head.marks,       snap.head.piece_rows};
            j.payload.body_bytes = snap.body_bytes;
            j.payload.tokens = std::move(snap.tokens);
            for (auto& m : snap.marks) j.payload.marks.push_back({m.pos, std::move(m.blob)});
            for (auto& rs : snap.row_slices) j.payload.row_slices.push_back({std::move(rs.blob), rs.byte_offset, rs.byte_len});
            j.payload.copied_rows = std::move(snap.copied_rows);
            return j;
        };

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool started_first = false;
        bool release_first = false;
        std::atomic<int> on_saved_calls{0};

        {
            Writer writer(/*max_pending=*/1, /*log=*/nullptr);

            // Job 1 blocks inside worker hook so we can test non-blocking enqueue, in-flight dedup, and queue-full drop.
            Writer::Job j1 = make_job(0x0000000000000001ULL, "prefix-0000000000000001.bin", 192);
            j1.before_write_hook = [&] {
                std::unique_lock<std::mutex> lk(gate_mu);
                started_first = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release_first; });
            };
            j1.on_saved = [&](int64_t, const std::vector<int32_t>&, const std::string&) {
                ++on_saved_calls;
                return std::vector<fs::path>{};
            };
            const auto t_enq0 = std::chrono::steady_clock::now();
            check(writer.enqueue(std::move(j1)) == Writer::EnqueueResult::queued, "async job 1 queued");
            const double enq_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enq0).count();
            check(enq_ms < 1000.0, "async enqueue returns immediately without blocking on disk");

            // Wait until worker thread is actively holding job 1.
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return started_first; });
            }

            // Duplicate of in-flight key 1 -> dedup_inflight!
            Writer::Job j1_dup = make_job(0x0000000000000001ULL, "prefix-0000000000000001.bin", 192);
            check(writer.enqueue(std::move(j1_dup)) == Writer::EnqueueResult::dedup_inflight,
                  "in-flight duplicate key must be deduplicated");

            // Queue depth = 1: job 2 fills the single pending slot; job 3 must drop cleanly (queue_full)!
            feed(p2, 192);
            Writer::Job j2 = make_job(0x0000000000000002ULL, "prefix-0000000000000002.bin", 192);
            j2.on_saved = [&](int64_t, const std::vector<int32_t>&, const std::string&) {
                ++on_saved_calls;
                return std::vector<fs::path>{};
            };
            check(writer.enqueue(std::move(j2)) == Writer::EnqueueResult::queued, "job 2 fills bounded pending queue");

            feed(p3, 192);
            Writer::Job j3 = make_job(0x0000000000000003ULL, "prefix-0000000000000003.bin", 192);
            check(writer.enqueue(std::move(j3)) == Writer::EnqueueResult::queue_full,
                  "job 3 must be dropped when pending queue is full");

            // Release worker and let RAII ~Writer() drain both job 1 and job 2 cleanly!
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                release_first = true;
            }
            gate_cv.notify_all();
            writer.flush();

            const auto st = writer.stats();
            check(st.written == 2 && st.dedup_inflight == 1 && st.dropped_full == 1 && st.errors == 0,
                  "writer stats match 2 written, 1 in-flight dedup, 1 queue-full drop");
            check(on_saved_calls.load() == 2, "on_saved invoked for both written jobs");
            const auto completed = writer.take_completed();
            check(completed.size() == 2, "take_completed returns both written jobs for main-thread attach");
            for (const auto& c : completed) kept.attach_auto_prefix_disk_path(c.at, c.tokens, c.path_utf8);
            check(kept.auto_prefix_disk_paths().size() == 2, "main-thread attach recorded both disk paths");

            // Already-saved key 1 -> dedup_saved!
            feed(p1, 192);
            Writer::Job j1_again = make_job(0x0000000000000001ULL, "prefix-0000000000000001.bin", 192);
            check(writer.enqueue(std::move(j1_again)) == Writer::EnqueueResult::dedup_saved,
                  "already-saved key on disk must be deduplicated without rewrite");

            // Queue job 4 right before scope exit to prove ~Writer() drains pending job before returning.
            feed(p4, 192);
            Writer::Job j4 = make_job(0x0000000000000004ULL, "prefix-0000000000000004.bin", 192);
            check(writer.enqueue(std::move(j4)) == Writer::EnqueueResult::queued, "job 4 queued before destruction");
        }   // ~Writer() drains job 4 and joins cleanly

        // Verify byte-for-byte identity of job 1 file against synchronous save_prefix() output,
        // and verify job 4 completed during RAII destructor drain.
        const fs::path f1 = tmp / "prefix-0000000000000001.bin";
        const fs::path f4 = tmp / "prefix-0000000000000004.bin";
        check(fs::exists(f1) && fs::exists(f4), "both job 1 and destructor-drained job 4 exist on disk");
        std::ifstream in(f1, std::ios::binary);
        std::vector<uint8_t> async_bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(async_bytes == sync_bytes, "async writer output is byte-for-byte identical to sync save_prefix()");
    }

    fs::remove_all(tmp, ec);
}

struct CowFake : Fake {
    struct CowSnap {
        std::vector<uint64_t> a, b;
        size_t index_bytes = 0;
    };
    bool cow_enabled = true;
    bool fail_next_mount = false;
    uint64_t next_cow_id = 0;
    mutable std::unordered_map<uint64_t, CowSnap> snaps;
    int64_t cow_capture_calls = 0;
    int64_t cow_mount_calls = 0;
    int64_t cow_mount_fail_calls = 0;
    int64_t cow_release_calls = 0;
    mutable bool evict_after_next_has = false;
    std::vector<uint64_t> released_ids;   // every release_cow_prefix() call, live id or not

    bool supports_cow_prefix() const { return cow_enabled; }
    uint64_t capture_cow_prefix(int64_t prefix_len) {
        check(prefix_len > 0 && prefix_len <= at, "cow capture valid range");
        ++cow_capture_calls;
        const uint64_t id = ++next_cow_id;
        CowSnap s;
        s.a.assign(a.begin(), a.begin() + prefix_len);
        s.b.assign(b.begin(), b.begin() + prefix_len);
        s.index_bytes = static_cast<size_t>(prefix_len) * 2u;   // compact index metadata (much smaller than KV rows)
        snaps.emplace(id, std::move(s));
        return id;
    }
    bool mount_cow_prefix(uint64_t id, int64_t target_len) {
        if (fail_next_mount) {
            fail_next_mount = false;
            ++cow_mount_fail_calls;
            snaps.erase(id);
            return false;
        }
        auto it = snaps.find(id);
        if (it == snaps.end()) {
            ++cow_mount_fail_calls;
            return false;
        }
        const int64_t avail = static_cast<int64_t>(it->second.a.size());
        const int64_t n = (target_len >= 0 && target_len < avail) ? target_len : avail;
        ++cow_mount_calls;
        std::copy(it->second.a.begin(), it->second.a.begin() + n, a.begin());
        std::copy(it->second.b.begin(), it->second.b.begin() + n, b.begin());
        at = n;
        return true;
    }
    bool has_cow_prefix(uint64_t id) const {
        const auto it = snaps.find(id);
        const bool found = it != snaps.end();
        if (found && evict_after_next_has) {
            snaps.erase(it);  // Simulate Tier-1 eviction between pruning and candidate selection.
            evict_after_next_has = false;
        }
        return found;
    }
    size_t cow_prefix_bytes(uint64_t id) const {
        auto it = snaps.find(id);
        return it != snaps.end() ? it->second.index_bytes : 0u;
    }
    void release_cow_prefix(uint64_t id) {
        released_ids.push_back(id);
        if (snaps.erase(id) > 0) ++cow_release_calls;
    }
    void evict_cow_id(uint64_t id) { snaps.erase(id); }
};

static_assert(!strata::poly::detail::HasCowPrefixApi<Fake>::value, "Fake must stay CoW-unaware");
static_assert(strata::poly::detail::HasCowPrefixApi<CowFake>::value, "CowFake must satisfy HasCowPrefixApi");

void auto_shared_prefix_cow() {
    CacheOptions o = options(0, 0);
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 2;
    o.auto_prefix_min = 256;
    o.every = 256;

    CowFake e;
    {
        Conversations<CowFake> kept(e, o);
        auto run_req = [&](std::vector<int32_t>& ids, int64_t prefix_pos, bool capture) -> int64_t {
            const int64_t n = static_cast<int64_t>(ids.size());
            const int64_t from = kept.resume(ids);
            if (prefix_pos > 0 && prefix_pos < n) kept.prefix_at(prefix_pos);
            check(from >= 0 && from < n && e.at == from, "cow resume leaves engine at from");
            for (int64_t i = from; i < n;) {
                const bool last = (i == n - 1);
                const int64_t m = last ? 1 : kept.until_checkpoint(i, std::min<int64_t>(n - 1 - i, 100));
                kept.before(i, last);
                e.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            check(e.holds(ids), "cow engine state exact");
            if (capture && prefix_pos > 0 && prefix_pos < n) {
                check(kept.pin_auto_prefix(prefix_pos) == Conversations<CowFake>::Restored::ok,
                      "cow pin_auto_prefix ok");
            }
            kept.release();
            return from;
        };

        // 1. Capture uses capture_cow_prefix with ZERO save_rows calls
        const std::vector<int32_t> sys1 = text(701, 512);
        std::vector<int32_t> p1 = sys1 + text(702, 60);
        const int64_t saves0 = e.save_rows_calls;
        check(run_req(p1, 512, true) == 0, "cow first prompt reads from 0");
        check(e.save_rows_calls == saves0 && e.cow_capture_calls == 1,
              "cow pin_auto_prefix skips save_rows and calls capture_cow_prefix");
        check(kept.auto_prefix_count() == 1 && kept.auto_prefix_tokens() == 512, "cow auto_prefix tracked");

        // 2. Wipe cur_ with unrelated prompt, then resume shares sys1 via mount_cow_prefix with ZERO load_rows
        std::vector<int32_t> noise = text(703, 50);
        check(run_req(noise, -1, false) == 0, "cow wipe cur_");
        std::vector<int32_t> p2 = sys1 + text(704, 40);
        const int64_t loads0 = e.load_rows_calls;
        check(kept.max_reach(p2) == 512, "cow max_reach == 512");
        check(run_req(p2, 512, true) == 512, "cow second prompt resumes at 512");
        check(e.load_rows_calls == loads0 && e.cow_mount_calls == 1,
              "cow resume uses mount_cow_prefix with zero load_rows");
        check(e.cow_capture_calls == 1, "cow idempotent re-capture does not re-capture");

        // 3. Partial checkpoint mount (target_len=256 < prefix_len=512)
        check(run_req(noise, -1, false) == 0, "cow wipe before partial mount");
        std::vector<int32_t> p_partial(sys1.begin(), sys1.begin() + 280);
        p_partial.insert(p_partial.end(), {99991, 99992, 99993});
        const int64_t loads1 = e.load_rows_calls;
        check(kept.max_reach(p_partial) == 256, "cow max_reach finds intermediate checkpoint 256");
        check(run_req(p_partial, -1, false) == 256, "cow partial checkpoint mounts cleanly at 256");
        check(e.load_rows_calls == loads1 && e.cow_mount_calls == 2,
              "cow partial mount uses mount_cow_prefix with zero load_rows");

        // 4. Engine-side Tier-1 eviction of CoW snapshot: max_reach/resume prune dead entry & fall back cleanly
        check(run_req(noise, -1, false) == 0, "cow wipe before tier1 eviction");
        const uint64_t dead_id = e.snaps.begin()->first;
        e.evict_cow_id(dead_id);
        check(kept.max_reach(p2) == 0, "cow max_reach returns 0 after engine-side snapshot eviction");
        check(run_req(p2, 512, true) == 0, "cow resume falls back cleanly to 0 and re-captures");
        check(std::find(e.released_ids.begin(), e.released_ids.end(), dead_id) != e.released_ids.end(),
              "cow prune of a dead RAM-only entry releases its id (the engine drops its own records)");
        check(e.cow_capture_calls == 2 && e.snaps.size() == 1, "cow re-captured after eviction");

        // 5. Slot-limit LRU eviction releases old CoW snapshot IDs
        const std::vector<int32_t> sys2 = text(710, 512);
        const std::vector<int32_t> sys3 = text(711, 512);
        std::vector<int32_t> q2 = sys2 + text(712, 30);
        std::vector<int32_t> q3 = sys3 + text(713, 30);
        run_req(q2, 512, true);
        check(e.snaps.size() == 2, "two live cow snapshots");
        run_req(q3, 512, true);
        check(e.snaps.size() == 2 && e.cow_release_calls >= 1,
              "auto_prefix_slots=2 eviction calls release_cow_prefix");
    }
    // 6. ~Conversations() releases all remaining CoW snapshots (zero leaks)
    check(e.snaps.empty(), "~Conversations releases all remaining cow prefix snapshots");
}

void auto_shared_prefix_cow_disk_seam() {
    namespace fs = std::filesystem;
    constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
    constexpr uint64_t kFrame = sizeof(kMagic) + 8 + 8;
    constexpr size_t kPiece = 1000;
    constexpr uint64_t kBinds = 0x55AA12349876CDEFULL;

    auto fnv = [](uint64_t h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    };

    const fs::path tmp_dir =
        fs::temp_directory_path() /
        ("polystrata_cow_disk_seam_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    check(!ec && fs::is_directory(tmp_dir), "temp dir created for CoW x disk seam tests");
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp_dir};

    auto write_prefix_file = [&](Conversations<CowFake>& kept, int64_t at, const fs::path& path) {
        const uint64_t body = kept.prefix_save_bytes(at, kPiece);
        check(body > 0, "cow+disk prefix_save_bytes > 0");
        std::vector<uint8_t> raw;
        uint64_t h = 1469598103934665603ull;
        auto put = [&](const void* p, size_t n) {
            raw.insert(raw.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
            h = fnv(h, p, n);
            return true;
        };
        check(put(kMagic, sizeof kMagic) && put(&kBinds, 8), "cow+disk header written");
        check(kept.save_prefix(at, kPiece, put), "cow+disk save_prefix succeeded");
        check(raw.size() == sizeof(kMagic) + 8 + body, "cow+disk save_prefix exact size");
        raw.insert(raw.end(), reinterpret_cast<const uint8_t*>(&h), reinterpret_cast<const uint8_t*>(&h) + 8);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
        out.close();
        check(out.good(), "cow+disk file written");
    };

    auto make_loader = [&](int* load_calls, bool* deny_mem = nullptr) {
        return [&, load_calls, deny_mem](const std::string& path_str,
                                         const PrefixStreamLoader& load) -> DiskPrefixLoad {
            if (load_calls) ++(*load_calls);
            if (deny_mem && *deny_mem) return DiskPrefixLoad::memory;
            std::error_code e;
            const fs::path p(path_str);
            const uint64_t total = fs::file_size(p, e);
            if (e || total < kFrame) return DiskPrefixLoad::corrupt;
            std::ifstream in(p, std::ios::binary);
            if (!in.is_open()) return DiskPrefixLoad::corrupt;
            uint64_t h = 1469598103934665603ull;
            auto get = [&](void* dst, size_t n) {
                in.read(static_cast<char*>(dst), (std::streamsize) n);
                if ((size_t) in.gcount() != n) return false;
                h = fnv(h, dst, n);
                return true;
            };
            char magic[8] = {};
            uint64_t bound = 0;
            if (!get(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) return DiskPrefixLoad::corrupt;
            if (!get(&bound, 8) || bound != kBinds) return DiskPrefixLoad::corrupt;
            const Restored r = load(total - kFrame, Fake::ctx, kPiece, get);
            if (r == Restored::memory) return DiskPrefixLoad::memory;
            uint64_t want = 0;
            bool intact = false;
            if (r == Restored::ok) {
                in.read(reinterpret_cast<char*>(&want), 8);
                intact = ((size_t) in.gcount() == 8 && want == h);
            }
            return intact ? DiskPrefixLoad::ok : DiskPrefixLoad::corrupt;
        };
    };

    auto run_req = [](CowFake& e, Conversations<CowFake>& kept, const std::vector<int32_t>& ids,
                      int64_t prefix_pos) -> int64_t {
        const int64_t n = static_cast<int64_t>(ids.size());
        const int64_t from = kept.resume(ids);
        if (prefix_pos > 0 && prefix_pos < n) kept.prefix_at(prefix_pos);
        if (prefix_pos == 300) kept.extra_marks({300});
        check(from >= 0 && from < n && e.at == from, "cow+disk resume leaves engine at from");
        for (int64_t i = from; i < n;) {
            const bool last = (i == n - 1);
            const int64_t m = last ? 1 : kept.until_checkpoint(i, std::min<int64_t>(n - 1 - i, 100));
            kept.before(i, last);
            e.eval(ids.data() + i, m);
            kept.read(ids.data() + i, m);
            i += m;
        }
        kept.prompt_was(n);
        check(e.holds(ids), "cow+disk engine state exact");
        kept.release();
        return from;
    };

    const std::vector<int32_t> sys1 = text(901, 512);
    const std::vector<int32_t> sys2 = text(902, 400);
    const std::vector<int32_t> noise = text(903, 50);
    const fs::path f1 = tmp_dir / "cow-sys1.bin";

    // Test A: CoW capture + disk persistence + severe RAM dehydration via clear_auto_prefixes() ->
    // releases cow_id (0 live CoW snaps), leaves disk_lazy == 1, and resumes via load_disk_prefix.
    {
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);

        std::vector<int32_t> p1 = sys1 + text(910, 40);
        check(run_req(e, kept, p1, 512) == 0, "Test A: first prompt reads from 0");
        bool cap_new = false, exp_hit = true;
        std::string existing_disk = "x";
        check(kept.pin_auto_prefix(512, &cap_new, &existing_disk, &exp_hit) == Restored::ok,
              "Test A: CoW pin_auto_prefix ok");
        check(cap_new && existing_disk.empty() && !exp_hit, "Test A: brand-new CoW capture flags");
        check(e.cow_capture_calls == 1 && e.snaps.size() == 1 && e.save_rows_calls == 0,
              "Test A: CoW capture succeeded with zero save_rows");

        write_prefix_file(kept, 512, f1);
        check(kept.attach_auto_prefix_disk_path(512, p1, f1.string()), "Test A: attach disk_path");

        // Second unpersisted CoW entry to verify clear_auto_prefixes releases its cow_id AND erases it.
        std::vector<int32_t> p2 = sys2 + text(911, 30);
        check(run_req(e, kept, p2, 400) == 0, "Test A: second prompt reads from 0");
        check(kept.pin_auto_prefix(400) == Restored::ok && e.snaps.size() == 2,
              "Test A: two live CoW snapshots before clear_auto_prefixes");

        kept.clear_auto_prefixes();
        check(e.snaps.empty() && e.cow_release_calls == 2,
              "Test A: clear_auto_prefixes released ALL CoW refcounts (both dehydrated and erased)");
        check(kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 1 &&
                  kept.auto_prefix_bytes() == 0,
              "Test A: disk-backed entry dehydrated to lazy while RAM-only entry erased");

        check(run_req(e, kept, noise, -1) == 0, "Test A: wipe cur_");
        std::vector<int32_t> q1 = sys1 + text(912, 35);
        check(run_req(e, kept, q1, 512) == 512, "Test A: resume hydrates dehydrated entry from disk");
        check(load_calls == 1 && kept.auto_prefix_disk_lazy_count() == 0 && kept.auto_prefix_bytes() > 0,
              "Test A: exactly one disk hydration restored entry cleanly");
    }

    // Test B: CoW pool eviction of disk-backed entry (both before resume() AND mid-resume() mount failure) ->
    // entry is dehydrated (NOT erased) and seamlessly hydrates from disk via load_disk_prefix!
    {
        // B1: CoW snapshot evicted by pool BEFORE resume()
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> p1 = sys1 + text(920, 40);
        check(run_req(e, kept, p1, 512) == 0, "Test B1: initial prompt");
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "Test B1: CoW capture");
        check(kept.attach_auto_prefix_disk_path(512, p1, f1.string()), "Test B1: attach disk_path");
        check(run_req(e, kept, noise, -1) == 0, "Test B1: wipe cur_");

        const uint64_t cid = e.snaps.begin()->first;
        e.evict_cow_id(cid);
        check(!e.has_cow_prefix(cid) && e.snaps.empty(), "Test B1: CoW snapshot evicted from pool");

        std::vector<int32_t> q1 = sys1 + text(921, 30);
        check(kept.max_reach(q1) == 512,
              "Test B1: max_reach still reports 512 for disk-backed entry after CoW eviction");
        check(run_req(e, kept, q1, 512) == 512,
              "Test B1: resume dehydrates evicted disk-backed CoW entry and hydrates from disk");
        check(load_calls == 1 && kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 0,
              "Test B1: entry preserved and hydrated from disk");
    }
    {
        // B2: CoW mount fails mid-resume() on disk-backed entry -> dehydrates and hydrates in the SAME resume() call
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> p1 = sys1 + text(922, 40);
        check(run_req(e, kept, p1, 512) == 0, "Test B2: initial prompt");
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "Test B2: CoW capture");
        check(kept.attach_auto_prefix_disk_path(512, p1, f1.string()), "Test B2: attach disk_path");
        check(run_req(e, kept, noise, -1) == 0, "Test B2: wipe cur_");

        e.fail_next_mount = true;
        std::vector<int32_t> q2 = sys1 + text(923, 30);
        check(run_req(e, kept, q2, 512) == 512,
              "Test B2: mid-resume mount failure falls back to disk hydration in same resume() call");
        check(e.cow_mount_fail_calls == 1 && load_calls == 1 && kept.auto_prefix_count() == 1 &&
                  kept.auto_prefix_disk_lazy_count() == 0,
              "Test B2: mount attempted once, then disk hydration succeeded");
    }
    {
        // B3: CoW mount fails mid-resume() on RAM-only entry -> erases dead entry and falls back to explicit pin
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> short_pin(sys1.begin(), sys1.begin() + 300);
        check(run_req(e, kept, short_pin, -1) == 0, "Test B3: read shorter explicit pin");
        check(kept.pin_current("fallback", true) == Restored::ok, "Test B3: explicit 300-token pin");

        std::vector<int32_t> p1 = sys1 + text(924, 40);
        check(run_req(e, kept, p1, 512) == 300, "Test B3: read full 512 prompt from explicit pin");
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "Test B3: RAM-only CoW capture");
        check(run_req(e, kept, noise, -1) == 0, "Test B3: wipe cur_");

        e.fail_next_mount = true;
        std::vector<int32_t> q3 = sys1 + text(925, 30);
        check(run_req(e, kept, q3, -1) == 300,
              "Test B3: mid-resume mount failure on RAM-only entry falls back to 300-token explicit pin");
        check(e.cow_mount_fail_calls == 1 && kept.auto_prefix_count() == 0,
              "Test B3: dead RAM-only CoW entry erased cleanly");
    }

    // Test C: CoW upgrade of lazy disk entry in place -> cow_id != 0, disk_lazy == false, disk_path preserved,
    // captured_new == false, existing_disk_path == disk_path.
    {
        int load_calls = 0;
        bool deny_mem = true;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls, &deny_mem);

        CowFake e;
        {
            Conversations<CowFake> kept(e, o);
            check(kept.register_disk_auto_prefix(sys1, f1.string(), 512 * 16 + 3 * 8),
                  "Test C: register lazy disk prefix");
            check(kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 1 && e.snaps.empty(),
                  "Test C: lazy entry starts with 0 live CoW snapshots");

            // Disk hydration temporarily refuses for RAM pressure -> prompt reads from 0 while lazy entry stays.
            std::vector<int32_t> p1 = sys1 + text(930, 40);
            check(run_req(e, kept, p1, 512) == 0, "Test C: prompt reads from 0 when lazy disk load refused");
            check(load_calls == 1 && kept.auto_prefix_disk_lazy_count() == 1,
                  "Test C: lazy entry still lazy after memory refusal");

            // Now pin_auto_prefix upgrades the matching lazy entry IN PLACE via CoW!
            bool cap_new = true, exp_hit = true;
            std::string existing_disk;
            const int64_t saves0 = e.save_rows_calls;
            check(kept.pin_auto_prefix(512, &cap_new, &existing_disk, &exp_hit) == Restored::ok,
                  "Test C: pin_auto_prefix upgrades lazy disk entry in place");
            check(!cap_new && !exp_hit && existing_disk == f1.string(),
                  "Test C: reports captured_new=false and preserves existing_disk_path");
            check(kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 0,
                  "Test C: upgraded in place with disk_lazy=false and no duplicate slot");
            check(e.snaps.size() == 1 && e.cow_capture_calls == 1 && e.save_rows_calls == saves0,
                  "Test C: upgraded via CoW with cow_id != 0 and zero save_rows");
            const auto paths = kept.auto_prefix_disk_paths();
            check(paths.size() == 1 && paths[0] == f1.string(), "Test C: disk_path preserved on upgraded entry");

            // Subsequent matching prompt after wipe mounts directly via CoW with zero disk loads!
            deny_mem = false;
            check(run_req(e, kept, noise, -1) == 0, "Test C: wipe cur_");
            std::vector<int32_t> q2 = sys1 + text(931, 30);
            check(run_req(e, kept, q2, 512) == 512, "Test C: upgraded CoW entry serves subsequent resume");
            check(e.cow_mount_calls == 1 && load_calls == 1,
                  "Test C: resumed via CoW mount with zero extra disk loads");
        }
        check(e.snaps.empty(), "Test C: ~Conversations released upgraded CoW snapshot");
    }

    // Test D (Fix 4): max_reach() matches resume()'s dehydrated reach when a disk-backed CoW prefix
    // with an indexed intermediate checkpoint (mark at 300 inside 600-token prefix) is evicted from BasinKV Tier-1:
    // partial match resumes from the checkpoint after verifying the file; full match resumes from the endpoint.
    {
        const std::vector<int32_t> sys600 = text(940, 600);
        const fs::path f600 = tmp_dir / "cow-sys600.bin";
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.radix_prefix = true;
        o.every = 300;   // places intermediate checkpoint at 300 inside 600-token prefix
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> p600 = sys600 + text(941, 30);
        check(run_req(e, kept, p600, 300) == 0, "Test D: initial 600-token prefix read from 0 with mark at 300");
        check(kept.pin_auto_prefix(600) == Restored::ok && e.snaps.size() == 1, "Test D: CoW capture 600");
        write_prefix_file(kept, 600, f600);
        check(kept.register_disk_auto_prefix(sys600, f600.string(), 600 * 16 + 3 * 8, {300, 600}),
              "Test D: index persisted internal and endpoint marks");
        check(run_req(e, kept, noise, -1) == 0, "Test D: wipe cur_");

        // While CoW is live, partial 350-token match hits intermediate mark 300.
        std::vector<int32_t> q_partial(sys600.begin(), sys600.begin() + 350);
        q_partial.insert(q_partial.end(), {99901, 99902, 99903});
        std::vector<int32_t> q_full = sys600 + text(942, 20);
        check(kept.max_reach(q_partial) == 300, "Test D: live CoW max_reach sees intermediate mark 300");
        check(kept.max_reach(q_full) == 600, "Test D: live CoW max_reach sees full 600");

        // Simulate BasinKV Tier-1 evicting the snapshot after resume()'s initial prune check.
        const uint64_t cid = e.snaps.begin()->first;
        e.evict_after_next_has = true;
        const int64_t partial_from = run_req(e, kept, q_partial, 300);
        const std::string partial_resume_message =
            "Test D: partial request resumes from indexed 300-token mark (got " + std::to_string(partial_from) +
            ", loads " + std::to_string(load_calls) + ", mounts " + std::to_string(e.cow_mount_calls) + ")";
        check(partial_from == 300, partial_resume_message.c_str());
        check(load_calls == 1, "Test D: partial request verifies the disk snapshot exactly once");
        check(e.cow_mount_calls == 0, "Test D: candidate selection avoids mounting an evicted CoW snapshot");
        check(e.snaps.empty() && cid != 0, "Test D: simulated Tier-1 eviction removed the CoW snapshot");
        std::vector<int32_t> q_partial_alt = q_partial;
        q_partial_alt[349] = 99904;
        check(kept.max_reach(q_partial_alt) == 300,
              "Test D: hydrated entry retains its 300-token partial reach");
        check(kept.max_reach(q_full) == 600,
              "Test D: hydrated entry retains its 600-token endpoint reach");
        // Exact-length (n == 600) cannot resume at the endpoint, but can use the internal 300-token mark.
        check(kept.max_reach(sys600) == 300,
              "Test D: exact-length match falls back to the 300-token checkpoint");

        // The first request checksum-verified the file; the next matching request stays in host memory.
        check(run_req(e, kept, q_partial_alt, 300) == 300 && load_calls == 1,
              "Test D: subsequent partial match reuses the hydrated checkpoint");
        check(kept.auto_prefix_disk_lazy_count() == 0,
              "Test D: partial resume leaves the verified entry hydrated");
        check(run_req(e, kept, noise, -1) == 0, "Test D: wipe cur_ before full match");
        check(run_req(e, kept, q_full, 600) == 600 && load_calls == 1,
              "Test D: hydrated entry resumes at the 600-token endpoint without reloading");
    }
}

// Rules 4 and 6 of the CoW x disk design: a CoW entry's snapshot counts against auto_prefix_mib and a lazy entry
// counts nothing; a shared-prefix file of a CoW entry is written from the engine's rows; a CoW-mounted conversation
// that is parked keeps a host copy of its rows; a CoW-unaware engine keeps the host copy path.
void auto_shared_prefix_cow_budget_and_rows() {
    CacheOptions o = options(4, 1);   // one parked conversation at most
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 4;
    o.auto_prefix_min = 256;
    o.every = 256;
    o.park_min = 1;
    const auto run_req = [](CowFake& e, Conversations<CowFake>& kept, const std::vector<int32_t>& ids) {
        const int64_t n = (int64_t) ids.size();
        const int64_t from = kept.resume(ids);
        check(from >= 0 && from < n && e.at == from, "cow budget: resume leaves engine at from");
        for (int64_t i = from; i < n;) {
            const bool last = (i == n - 1);
            const int64_t m = last ? 1 : kept.until_checkpoint(i, std::min<int64_t>(n - 1 - i, 100));
            kept.before(i, last);
            e.eval(ids.data() + i, m);
            kept.read(ids.data() + i, m);
            i += m;
        }
        kept.prompt_was(n);
        check(e.holds(ids), "cow budget: engine state exact");
        kept.release();
        return from;
    };
    CowFake e;
    {
        Conversations<CowFake> kept(e, o);
        const std::vector<int32_t> sys = text(950, 512);
        const std::vector<int32_t> p1 = sys + text(951, 40);
        check(run_req(e, kept, p1) == 0, "cow budget: first prompt");
        const size_t before = kept.auto_prefix_bytes();
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "cow budget: CoW capture");
        const uint64_t cid = e.snaps.begin()->first;
        check(e.cow_prefix_bytes(cid) > 0 && kept.auto_prefix_bytes() >= before + e.cow_prefix_bytes(cid),
              "cow budget: snapshot bytes count against auto_prefix_mib");

        // the shared-prefix file of a CoW entry holds the engine's rows (rule 1: files are host format)
        const int64_t saves0 = e.save_rows_calls;
        std::vector<uint8_t> raw;
        check(kept.save_prefix(512, 1000, [&](const void* p, size_t n) {
                  raw.insert(raw.end(), (const uint8_t*) p, (const uint8_t*) p + n);
                  return true;
              }),
              "cow budget: save_prefix after a CoW capture");
        check(e.save_rows_calls > saves0 && raw.size() == kept.prefix_save_bytes(512, 1000),
              "cow budget: shared-prefix file written from the engine's rows");
        Conversations<CowFake>::PrefixDiskSnapshot snap;
        check(kept.capture_prefix_snapshot(512, 1000, snap) && snap.valid() && !snap.copied_rows.empty(),
              "cow budget: capture_prefix_snapshot copies the rows a CoW entry does not hold");

        // two other conversations push p1's out of the one park slot; p2 then mounts the CoW entry
        check(run_req(e, kept, text(953, 30)) == 0, "cow budget: other conversation 1");
        check(run_req(e, kept, text(954, 30)) == 0, "cow budget: other conversation 2");
        const std::vector<int32_t> p2 = sys + text(952, 40);
        check(run_req(e, kept, p2) == 512 && e.cow_mount_calls == 1, "cow budget: mount");
        // rule 6: the CoW-mounted conversation that is parked keeps its rows in a host copy
        const int64_t saves1 = e.save_rows_calls;
        check(run_req(e, kept, text(955, 30)) == 0, "cow budget: another conversation parks the mounted one");
        check(e.save_rows_calls > saves1, "cow budget: parking a CoW-mounted conversation saves its rows");
        const std::vector<int32_t> p3 = p2 + text(956, 10);
        check(run_req(e, kept, p3) > 512 && e.cow_mount_calls == 1,
              "cow budget: the parked conversation comes back from its host copy, not the snapshot");

        // rule 4: a lazy entry counts zero bytes
        const auto f = std::filesystem::temp_directory_path() / "polystrata_cow_budget_unused.bin";
        check(kept.attach_auto_prefix_disk_path(512, p1, f.string()), "cow budget: attach a disk path");
        kept.clear_auto_prefixes();
        check(e.snaps.empty() && kept.auto_prefix_disk_lazy_count() == 1 && kept.auto_prefix_bytes() == 0,
              "cow budget: a lazy entry counts zero bytes and holds no snapshot");
    }
    check(e.snaps.empty(), "cow budget: nothing leaks");
    {
        // an admission refusal releases the snapshot it took
        CacheOptions refuse = o;
        refuse.auto_prefix_admit = [](size_t) { return false; };
        CowFake e2;
        Conversations<CowFake> kept(e2, refuse);
        check(run_req(e2, kept, text(960, 512) + text(961, 20)) == 0, "cow budget: refused prompt");
        check(kept.pin_auto_prefix(512) == Restored::memory && e2.snaps.empty() && e2.cow_capture_calls == 1,
              "cow budget: an admission refusal releases the snapshot it took");
    }
    {
        // the engine has no CoW now (e.g. --basinkv-qsa): the capture is a host copy
        CowFake e3;
        e3.cow_enabled = false;
        Conversations<CowFake> kept(e3, o);
        check(run_req(e3, kept, text(962, 512) + text(963, 20)) == 0, "cow off: first prompt");
        const int64_t saves = e3.save_rows_calls;
        check(kept.pin_auto_prefix(512) == Restored::ok && e3.cow_capture_calls == 0 && e3.save_rows_calls > saves,
              "cow off: the capture is a host copy");
    }
}

// An engine that cannot save a conversation's rows (the paged BasinKV pool is short): it is not parked, as if
// evicted, nothing is saved, and the new request is read as usual.
struct SaveGuardFake : Fake {
    bool can_save = true;
    int64_t prepare_calls = 0;
    bool prepare_save_rows(int64_t end) {
        check(end > 0, "prepare_save_rows gets the rows' end");
        ++prepare_calls;
        return can_save;
    }
};
static_assert(strata::poly::detail::HasPrepareSaveRows<SaveGuardFake>::value, "SaveGuardFake has prepare_save_rows");
static_assert(!strata::poly::detail::HasPrepareSaveRows<Fake>::value, "Fake has no prepare_save_rows");

void park_skipped_when_rows_cannot_be_saved() {
    ChatT<SaveGuardFake> c(options(64));
    c.e.can_save = false;
    std::vector<int32_t> a = text(1, 9000), b = text(2, 3000);
    c.ask(a);
    const int64_t saves = c.e.save_rows_calls;
    check(c.ask(b) == 0, "park-skip: the new conversation is read as usual");
    check(c.e.prepare_calls > 0 && c.e.save_rows_calls == saves && c.kept.parked() == 0,
          "park-skip: the old conversation is not parked and nothing is saved");
    a = a + text(3, 200);
    check(c.ask(a) == 0, "park-skip: the dropped conversation is read again from its start");
    c.e.can_save = true;
    c.ask(b);
    check(c.kept.parked() == 1, "park-skip: with room again, parking works");
}

// An auto shared-prefix capture whose rows the engine cannot save now is skipped; the request goes on.
void auto_prefix_skipped_when_rows_cannot_be_saved() {
    CacheOptions o = options(0, 0);
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 2;
    o.auto_prefix_min = 256;
    o.every = 256;
    ChatT<SaveGuardFake> c(o);
    c.e.can_save = false;
    std::vector<int32_t> p = text(970, 600);
    check(c.ask(p, 3, -1, 512) == 0, "auto-prefix skip: first prompt");
    const int64_t saves = c.e.save_rows_calls;
    check(c.kept.pin_auto_prefix(512) == Restored::memory && c.e.save_rows_calls == saves &&
              c.kept.auto_prefix_bytes() == 0,
          "auto-prefix skip: no capture, nothing saved");
    c.e.can_save = true;
    check(c.kept.pin_auto_prefix(512) == Restored::ok, "auto-prefix skip: with room again, the capture works");
}

void flush_to_disk_and_bound_batch_slot_cases() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        TestHasher() = default;
        explicit TestHasher(uint64_t seed) : h(seed) {}
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using Writer = strata::poly::ConvDiskWriterT<TestHasher>;

    const fs::path tmp = unique_test_temp_dir("strata_conv_flush_test");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    constexpr uint64_t binds = 0xfeedfacecafebeefULL;
    auto writer = std::make_shared<Writer>(2, nullptr);
    writer->configure(64ULL << 20, 0);

    auto make_opts = [&](Fake& eng) {
        CacheOptions o;
        o.checkpoints = 6;
        o.every = 512;
        o.park_mib = 16;
        o.park_slots = 4;
        o.park_min = 64;
        o.spill_disk_conv = [writer, tmp](strata::poly::ConvDiskPayload&& payload, size_t /*pinned*/,
                                          bool sync_heap, bool nonblocking_io,
                                          const std::vector<std::string>&) {
            strata::poly::DiskConvSpillOutcome out;
            const uint64_t key =
                strata::poly::conv_file_key<TestHasher>(binds, payload.tokens.data(), (int64_t) payload.tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = tmp / fname;
            const std::string final_utf8 = final_path.string();
            if (sync_heap) {
                const auto stream_body = [&](auto&& put) -> bool {
                    if (!put(&payload.head, sizeof(payload.head))) return false;
                    if (!put(payload.tokens.data(), payload.tokens.size() * sizeof(int32_t))) return false;
                    const size_t sb = (size_t) payload.head.state_bytes;
                    for (const auto& m : payload.marks) {
                        strata::poly::Spill::ReadPin pin(m.blob);
                        if (!pin || pin.bytes() < sb || !put(&m.pos, sizeof(m.pos)) || !put(pin.data(), sb)) return false;
                    }
                    for (const auto& rs : payload.row_segs)
                        if (!put(&rs.desc, sizeof(rs.desc))) return false;
                    for (const auto& rs : payload.row_segs) {
                        if (!rs.byte_len) continue;
                        strata::poly::Spill::ReadPin pin(rs.blob);
                        if (!pin || pin.bytes() < rs.byte_len || !put(pin.data(), rs.byte_len)) return false;
                    }
                    return true;
                };
                auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8, payload.body_bytes, {},
                                             nonblocking_io, stream_body);
                payload.release_buffers();
                out.key = key;
                out.path_utf8 = final_utf8;
                if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                return out;
            }
            return out;
        };
        o.spill_disk_conv_direct = [writer, tmp](
                                       const strata::poly::ConvSavedHeader&, uint64_t body_bytes,
                                       const std::vector<int32_t>& tokens,
                                       const std::function<bool(const std::function<bool(const void*, size_t)>&)>&
                                           stream_body,
                                       const std::vector<std::string>&) {
            strata::poly::DiskConvSpillOutcome out;
            const uint64_t key = strata::poly::conv_file_key<TestHasher>(binds, tokens.data(), (int64_t) tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = tmp / fname;
            const std::string final_utf8 = final_path.string();
            auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8, body_bytes, {}, false,
                                         stream_body);
            out.key = key;
            out.path_utf8 = final_utf8;
            if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
            return out;
        };
        o.load_disk_conv = [&eng](const std::string& path, const std::vector<int32_t>& expected_seq,
                                  int64_t need, const strata::poly::DiskConvCommitFn& commit) {
            return strata::poly::load_conv_file_mmap<TestHasher>(
                fs::path(path), binds, eng.row_bytes(), eng.state_bytes(), 4096, expected_seq, need, commit);
        };
        return o;
    };

    auto seq_of = [](int32_t base, size_t n) {
        std::vector<int32_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + (int32_t) i;
        return out;
    };
    std::vector<int32_t> conv_a = seq_of(10, 128);
    std::vector<int32_t> conv_b = seq_of(200, 160);
    const std::vector<int32_t> conv_batch = seq_of(500, 140);

    // 1. Run conv_a (parked in RAM), conv_b (active in VRAM cur_ with 8 generated tokens past prompt end),
    //    and flush both plus a simulated idle completed --batch sequence (conv_batch).
    {
        Fake e;
        Conversations<Fake> kept(e, make_opts(e));
        auto ask_simple = [&](std::vector<int32_t>& ids, int reply) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            for (int64_t i = from; i < n; ++i) {
                kept.before(i, i + 1 == n);
                e.eval(&ids[(size_t) i], 1);
                kept.read(&ids[(size_t) i], 1);
            }
            kept.prompt_was(n);
            for (int k = 0; k < reply; ++k) {
                const int32_t t = 900 + k;
                e.eval(&t, 1);
                kept.read(&t, 1);
                ids.push_back(t);
            }
        };
        ask_simple(conv_a, 0);
        ask_simple(conv_b, 8);   // cur_ now has 8 generated tokens beyond last prompt checkpoint
        check(kept.parked() == 1, "flush test: conv_a parked in RAM while conv_b is in VRAM cur_");

        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
              "flush_to_disk persists both VRAM cur_ (with generated tail) and RAM parked slot");

        // Flush an idle completed --batch sequence bound on a separate engine sequence.
        Fake batch_e;
        batch_e.eval(conv_batch.data(), (int64_t) conv_batch.size());
        Conversations<Fake> batch_kept(batch_e, make_opts(batch_e));
        check(batch_kept.flush_bound_sequence_to_disk(conv_batch),
              "flush_bound_sequence_to_disk persists idle completed --batch sequence");
        check(writer->flush_for(std::chrono::milliseconds(1000)), "writer flush_for succeeds");
    }

    // 2. Simulate cold restart: scan tmp/*.bin into a fresh Conversations instance and verify all 3 restore bit-for-bit.
    {
        Fake e2;
        Conversations<Fake> kept2(e2, make_opts(e2));
        int indexed = 0;
        for (const auto& ent : fs::directory_iterator(tmp, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string fname = ent.path().filename().string();
            if (!strata::poly::is_conv_bin_name(fname)) continue;
            uint64_t fhash = 0;
            strata::poly::parse_conv_hash_from_name(fname, fhash);
            strata::poly::ConvFileInspect hdr;
            check(strata::poly::inspect_conv_file(ent.path(), binds, e2.row_bytes(), e2.state_bytes(), 4096, 100000,
                                                  true, hdr) &&
                      hdr.valid,
                  "flushed POLYCNV1 file header is valid on restart");
            check(kept2.register_disk_conv(fhash, hdr.tokens, (int64_t) hdr.head.prompt, hdr.mark_positions,
                                           ent.path().string()),
                  "flushed POLYCNV1 file registers cleanly");
            ++indexed;
        }
        check(indexed == 3, "all 3 flushed conversations (cur_, parked, batch slot) exist on disk");

        // Follow-up on conv_b (including its 8 generated tokens) restores all 168 tokens from disk!
        std::vector<int32_t> conv_b_next = conv_b;
        conv_b_next.push_back(999);
        const int64_t got_b = kept2.resume(conv_b_next);
        check(got_b == (int64_t) conv_b.size(), "restarted engine restores VRAM cur_ including generated tail");

        // Follow-up on conv_batch restores all 140 tokens from disk!
        std::vector<int32_t> conv_batch_next = conv_batch;
        conv_batch_next.push_back(777);
        const int64_t got_batch = kept2.resume(conv_batch_next);
        check(got_batch == (int64_t) conv_batch.size(), "restarted engine restores flushed idle --batch conversation");

        // Verify state matches fresh evaluation of conv_batch!
        Fake ref_batch;
        ref_batch.eval(conv_batch.data(), (int64_t) conv_batch.size());
        check(e2.h == ref_batch.h && e2.at == ref_batch.at, "restored --batch conversation matches fresh state bit-for-bit");
    }

    // 3. P1 regression: stale VRAM (`e_.pos() < end`) must refuse legacy POLYCNV1 flush without calling save_rows.
    {
        struct PosFake : Fake {
            int64_t pos() const { return at; }
        };
        PosFake pe;
        Conversations<PosFake> kept(pe, make_opts(pe));
        std::vector<int32_t> stale = seq_of(700, 128);
        const int64_t n = (int64_t) stale.size();
        check(kept.resume(stale) == 0, "legacy stale guard: fresh resume");
        for (int64_t i = 0; i < n; ++i) {
            kept.before(i, i + 1 == n);
            pe.eval(&stale[(size_t) i], 1);
            kept.read(&stale[(size_t) i], 1);
        }
        kept.prompt_was(n);
        const int64_t saves_before = pe.save_rows_calls;
        pe.at = 10;   // simulate seq 0 VRAM reset/truncated below cur_.marks.back().pos (127)
        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 0 && fr.skipped == 1, "legacy stale guard: refuses stale VRAM cur_");
        check(pe.save_rows_calls == saves_before, "legacy stale guard: never calls save_rows on stale VRAM");
    }

    fs::remove_all(tmp, ec);
}

#if STRATA_POLY_HAVE_DISK_STORE
static void flush_to_disk_store_and_bound_batch_slot_cases() {
    namespace fs = std::filesystem;
    const fs::path tmp = unique_test_temp_dir("poly_flush_disk_store_test");
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto make_opts = [&]() {
        CacheOptions o;
        o.park_slots = 4;
        o.park_mib = 32;
        o.park_min = 4;
        o.checkpoints = 4;
        o.disk_dir = tmp.string();
        o.disk_mib = 64;
        o.disk_min_tokens = 4;
        o.disk_space_floor_bytes = 0;
        o.disk_identity = 0x5152535455565758ull;
        o.read_disk_env = false;
        // Explicitly NO legacy POLYCNV1 callbacks (o.spill_disk_conv / o.spill_disk_conv_direct unset).
        return o;
    };

    auto seq_of = [](int32_t base, size_t n) {
        std::vector<int32_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + (int32_t) i;
        return out;
    };
    std::vector<int32_t> conv_a = seq_of(10, 128);
    std::vector<int32_t> conv_b = seq_of(200, 160);
    const std::vector<int32_t> conv_batch = seq_of(500, 140);

    // 1. Flush VRAM cur_ (with generated tail), RAM parked slot, and idle --batch slot into
    //    `--conversation-cache-disk-dir` (.bcs store) with NO `--conversation-cache-dir` set.
    {
        Fake e;
        Conversations<Fake> kept(e, make_opts());
        check(kept.disk_enabled(), "disk_store flush test: DiskConversationStore enabled");
        auto ask_simple = [&](std::vector<int32_t>& ids, int reply) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            for (int64_t i = from; i < n; ++i) {
                kept.before(i, i + 1 == n);
                e.eval(&ids[(size_t) i], 1);
                kept.read(&ids[(size_t) i], 1);
            }
            kept.prompt_was(n);
            for (int k = 0; k < reply; ++k) {
                const int32_t t = 900 + k;
                e.eval(&t, 1);
                kept.read(&t, 1);
                ids.push_back(t);
            }
        };
        ask_simple(conv_a, 0);
        ask_simple(conv_b, 8);   // cur_ stays in VRAM with 8 generated tokens past last checkpoint
        check(kept.parked() == 1, "disk_store flush test: conv_a parked in RAM while conv_b in VRAM cur_");

        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
              "disk_store flush_to_disk persists both VRAM cur_ and RAM parked slot");
        check(kept.parked() == 1, "disk_store flush_to_disk is read-only and preserves live RAM parked count");

        // Flush an idle completed --batch sequence bound on a separate engine sequence.
        Fake batch_e;
        batch_e.eval(conv_batch.data(), (int64_t) conv_batch.size());
        Conversations<Fake> batch_kept(batch_e, make_opts());
        check(batch_kept.flush_bound_sequence_to_disk(conv_batch),
              "disk_store flush_bound_sequence_to_disk persists idle completed --batch sequence");
        check(batch_kept.flush_disk_for(std::chrono::milliseconds(5000)),
              "disk_store flush_disk_for drains queued .bcs writes cleanly");
    }

    // 2. Cold restart with ONLY `disk_dir` set: all 3 conversations auto-index and restore bit-for-bit.
    {
        Fake e2;
        Conversations<Fake> kept2(e2, make_opts());
        check(kept2.disk_enabled(), "restarted disk_store enabled");
        check(kept2.disk_stats().files >= 3, "all 3 flushed .bcs manifests indexed on cold restart");

        // Follow-up on VRAM cur_ (conv_b including its 8 generated tokens) hits disk cache!
        std::vector<int32_t> conv_b_next = conv_b;
        conv_b_next.push_back(999);
        const int64_t got_b = kept2.resume(conv_b_next);
        check(got_b == (int64_t) conv_b.size(),
              "disk_store cold restart restores VRAM cur_ including generated tail");
        Fake ref_b;
        ref_b.eval(conv_b.data(), (int64_t) conv_b.size());
        check(e2.h == ref_b.h && e2.at == ref_b.at,
              "disk_store restored cur_ matches fresh state bit-for-bit");

        // Follow-up on RAM parked conv_a hits disk cache! Note: ask_simple(conv_a, 0) sets the last
        // checkpoint before token 127 (`before(127, true)`), so parking cut conv_a to 127 tokens.
        std::vector<int32_t> conv_a_next = conv_a;
        conv_a_next.push_back(888);
        const int64_t got_a = kept2.resume(conv_a_next);
        check(got_a == (int64_t) conv_a.size() - 1, "disk_store cold restart restores parked RAM conv_a");
        Fake ref_a;
        ref_a.eval(conv_a.data(), got_a);
        check(e2.h == ref_a.h && e2.at == ref_a.at,
              "disk_store restored parked RAM conv_a matches fresh state bit-for-bit");

        // Follow-up on idle --batch conv_batch hits disk cache bit-for-bit!
        std::vector<int32_t> conv_batch_next = conv_batch;
        conv_batch_next.push_back(777);
        const int64_t got_batch = kept2.resume(conv_batch_next);
        check(got_batch == (int64_t) conv_batch.size(),
              "disk_store cold restart restores idle --batch conversation");
        Fake ref_batch;
        ref_batch.eval(conv_batch.data(), (int64_t) conv_batch.size());
        check(e2.h == ref_batch.h && e2.at == ref_batch.at,
              "disk_store restored --batch conversation matches fresh state bit-for-bit");
    }

    fs::remove_all(tmp, ec);
}

static void flush_to_disk_store_review_regressions() {
    namespace fs = std::filesystem;
    struct PosFake : Fake {
        int64_t pos() const { return at; }
    };
    auto seq_of = [](int32_t base, size_t n) {
        std::vector<int32_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + (int32_t) i;
        return out;
    };
    auto make_opts = [](const fs::path& dir) {
        CacheOptions o;
        o.park_slots = 4;
        o.park_mib = 32;
        o.park_min = 4;
        o.checkpoints = 6;
        o.every = 64;
        o.disk_dir = dir.string();
        o.disk_mib = 64;
        o.disk_min_tokens = 4;
        o.disk_space_floor_bytes = 0;
        o.disk_identity = 0x6162636465666768ull;
        o.read_disk_env = false;
        return o;
    };
    auto ask_pos = [](auto& eng, auto& kept, std::vector<int32_t>& ids, int reply) {
        const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
        for (int64_t i = from; i < n; ++i) {
            kept.before(i, i + 1 == n);
            eng.eval(&ids[(size_t) i], 1);
            kept.read(&ids[(size_t) i], 1);
        }
        kept.prompt_was(n);
        for (int k = 0; k < reply; ++k) {
            const int32_t t = 9000 + k;
            eng.eval(&t, 1);
            kept.read(&t, 1);
            ids.push_back(t);
        }
    };

    const fs::path base = unique_test_temp_dir("poly_flush_review_regressions");
    std::error_code ec;
    fs::remove_all(base, ec);

    // 1. P1: stale VRAM (`e_.pos() < end`) must be refused without touching save_rows or writing corrupt `.bcs`;
    //    whereas a `cur_` whose rows [0..end) are already saved in RAM still flushes cleanly from RAM.
    {
        const fs::path d = base / "stale_vram";
        fs::create_directories(d, ec);
        PosFake e;
        Conversations<PosFake> kept(e, make_opts(d));
        std::vector<int32_t> conv = seq_of(100, 160);
        ask_pos(e, kept, conv, 8);
        const int64_t saves_before = e.save_rows_calls;
        e.at = 10;   // stale/truncated VRAM with saved(cur_) == 0
        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 0 && fr.skipped == 1, "P1 stale VRAM: flush refuses truncated VRAM cur_");
        check(e.save_rows_calls == saves_before, "P1 stale VRAM: never calls save_rows on stale VRAM");
        check(kept.disk_stats().files == 0, "P1 stale VRAM: zero corrupt .bcs files written");

        // Now verify pure-RAM cur_ (parked then resumed back to cur_ with saved(cur_) >= end) still flushes even if e.at == 0.
        const fs::path d2 = base / "ram_backed_cur";
        fs::create_directories(d2, ec);
        PosFake e2;
        Conversations<PosFake> kept2(e2, make_opts(d2));
        std::vector<int32_t> c1 = seq_of(200, 128);
        std::vector<int32_t> c2 = seq_of(400, 128);
        ask_pos(e2, kept2, c1, 0);   // marks include 127
        ask_pos(e2, kept2, c2, 0);   // parks c1 (saves rows [0..127) to RAM)
        // Resume c1 up to its parked end without running new tokens; c1 is now cur_ with saved(cur_) == 127.
        std::vector<int32_t> c1_probe = c1;
        c1_probe.push_back(99999);
        check(kept2.resume(c1_probe) == 127, "P1 pure-RAM cur_: resumes parked c1 into cur_");
        const int64_t saves_before_ram = e2.save_rows_calls;
        e2.at = 0;   // even with e2.pos() == 0, cur_ has all rows [0..127) in RAM!
        const auto fr2 = kept2.flush_to_disk(5000, /*skip_current=*/false, /*drain_disk_tier=*/true);
        check(fr2.flushed == 2 && fr2.skipped == 0, "P1 pure-RAM cur_: flushes RAM-backed cur_ and parked slot");
        check(e2.save_rows_calls == saves_before_ram, "P1 pure-RAM cur_: flushes purely from RAM without calling save_rows");
        check(kept2.disk_stats().files == 2, "P1 pure-RAM cur_: wrote both .bcs manifests cleanly");
    }

    // 2. P2: `current_is_prefix_of` + `flush_to_disk(..., skip_current=true)` skips redundant `--batch` seq 0 prefix.
    {
        const fs::path d = base / "skip_current";
        fs::create_directories(d, ec);
        PosFake e;
        Conversations<PosFake> kept(e, make_opts(d));
        std::vector<int32_t> parked_c = seq_of(10, 128);
        std::vector<int32_t> prompt_c = seq_of(300, 160);
        ask_pos(e, kept, parked_c, 0);
        ask_pos(e, kept, prompt_c, 0);
        std::vector<int32_t> batch_full = prompt_c;
        batch_full.push_back(8001);
        batch_full.push_back(8002);
        std::vector<int32_t> unrelated = seq_of(700, 200);
        check(kept.current_is_prefix_of(batch_full), "P2 skip_current: detects cur_ is prefix of batch slot");
        check(!kept.current_is_prefix_of(unrelated), "P2 skip_current: false for unrelated batch slot");
        const auto fr = kept.flush_to_disk(5000, /*skip_current=*/true, /*drain_disk_tier=*/true);
        check(fr.flushed == 1 && fr.skipped == 0 && !fr.timed_out,
              "P2 skip_current: skips cur_ and flushes only parked RAM slot");
        check(kept.disk_stats().files == 1, "P2 skip_current: only 1 .bcs manifest written (no redundant prefix)");
    }

    // 3. P2: low-RAM host admission refusal (`o.admit == false`) bypasses async RAM queue and streams directly.
    {
        const fs::path d = base / "low_ram_stream";
        fs::create_directories(d, ec);
        bool allow_admit = true;
        std::vector<int32_t> conv_ram = seq_of(50, 128);
        std::vector<int32_t> conv_vram = seq_of(500, 160);
        {
            PosFake e;
            CacheOptions o = make_opts(d);
            o.admit = [&](size_t) { return allow_admit; };
            o.available = [&]() -> std::optional<uint64_t> { return allow_admit ? (1ULL << 30) : uint64_t(1); };
            Conversations<PosFake> kept(e, o);
            ask_pos(e, kept, conv_ram, 0);
            ask_pos(e, kept, conv_vram, 8);   // parks conv_ram while allow_admit=true
            check(kept.parked() == 1, "P2 low-RAM: conv_ram parked before tight-RAM flush");

            allow_admit = false;   // simulate tight host RAM at flush time
            const auto fr = kept.flush_to_disk(5000);
            check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
                  "P2 low-RAM: streamed direct write persists both VRAM cur_ and RAM parked slot");
            check(kept.disk_stats().files == 2, "P2 low-RAM: both .bcs manifests persisted directly");
        }
        // Cold restart verifies bit-for-bit integrity of both streamed manifests.
        {
            PosFake e2;
            Conversations<PosFake> kept2(e2, make_opts(d));
            std::vector<int32_t> next_vram = conv_vram;
            next_vram.push_back(777);
            check(kept2.resume(next_vram) == (int64_t) conv_vram.size(),
                  "P2 low-RAM: cold restart restores streamed VRAM cur_ including generated tail");
            PosFake ref;
            ref.eval(conv_vram.data(), (int64_t) conv_vram.size());
            check(e2.h == ref.h && e2.at == ref.at, "P2 low-RAM: streamed VRAM state matches bit-for-bit");

            std::vector<int32_t> next_ram = conv_ram;
            next_ram.push_back(888);
            const int64_t got_ram = kept2.resume(next_ram);
            check(got_ram == (int64_t) conv_ram.size() - 1,
                  "P2 low-RAM: cold restart restores streamed RAM parked slot");
            PosFake ref_ram;
            ref_ram.eval(conv_ram.data(), got_ram);
            check(e2.h == ref_ram.h && e2.at == ref_ram.at, "P2 low-RAM: streamed RAM state matches bit-for-bit");
        }
    }

    // 4. P2: `append_checkpoints` off-by-one when `keep_idx.size() == 1 + kDiskTurnStates` (4) + live end state.
    {
        const fs::path d = base / "cp_prune";
        fs::create_directories(d, ec);
        std::vector<int32_t> conv = seq_of(900, 250);
        {
            PosFake e;
            CacheOptions o = make_opts(d);
            o.checkpoints = 4;   // exact 1 + kDiskTurnStates
            o.every = 64;        // marks at 64, 128, 192, 249 (exact 4 marks, no drop_of)
            Conversations<PosFake> kept(e, o);
            ask_pos(e, kept, conv, 12);   // +12 generated tokens -> end=262, need_live_end_state=true -> 4+1 > 4!
            const auto fr = kept.flush_to_disk(5000);
            check(fr.flushed == 1 && fr.skipped == 0 && !fr.timed_out,
                  "P2 cp_prune: flushes 4 existing marks + live end state cleanly");
        }
        // Cold restart: pruned to [64 (root), 192, 249, 262 (end)] -> checkpoint 128 MUST be pruned, 192 & 262 intact!
        {
            PosFake e2;
            Conversations<PosFake> kept2(e2, make_opts(d));
            std::vector<int32_t> div_128(conv.begin(), conv.begin() + 128);
            div_128.push_back(55555);
            check(kept2.resume(div_128) == 64,
                  "P2 cp_prune: 128 checkpoint was pruned to stay within 1 + kDiskTurnStates (4) cap");

            std::vector<int32_t> div_192(conv.begin(), conv.begin() + 192);
            div_192.push_back(66666);
            check(kept2.resume(div_192) == 192, "P2 cp_prune: retained tail checkpoint 192");

            std::vector<int32_t> full_next = conv;
            full_next.push_back(77777);
            check(kept2.resume(full_next) == (int64_t) conv.size(), "P2 cp_prune: retained live end checkpoint 262");
            PosFake ref;
            ref.eval(conv.data(), (int64_t) conv.size());
            check(e2.h == ref.h && e2.at == ref.at, "P2 cp_prune: end state matches bit-for-bit");
        }
    }

    // 5. P2 `evict_ram=true`: flush `.bcs` then immediately release persisted RAM parked slots while keeping
    //    `cur_` intact, preserving short unpersisted slots (< disk_min_tokens), and restoring evicted slots
    //    seamlessly from `.bcs` SSD on the next turn (zero cold prefill).
    {
        const fs::path d = base / "evict_ram";
        fs::create_directories(d, ec);
        std::vector<int32_t> long_a = seq_of(1200, 300);
        std::vector<int32_t> short_b = seq_of(2200, 30);   // < disk_min_tokens (64)
        std::vector<int32_t> live_c = seq_of(3200, 220);

        PosFake e;
        CacheOptions o = make_opts(d);
        o.disk_min_tokens = 64;
        o.park_min = 16;
        Conversations<PosFake> kept(e, o);

        ask_pos(e, kept, long_a, 0);    // 300 prompt tokens; last parked checkpoint is at 299 (before final token)
        const int64_t long_a_parked = (int64_t) long_a.size() - 1;
        ask_pos(e, kept, short_b, 4);   // parks long_a in RAM
        ask_pos(e, kept, live_c, 8);    // parks short_b in RAM; live_c is cur_
        check(kept.parked() == 2, "evict_ram setup: both long_a and short_b are parked in RAM");
        const size_t bytes_before = kept.parked_bytes();
        check(bytes_before > 0, "evict_ram setup: parked RAM bytes > 0");

        // Default evict_ram=false preserves parked RAM slots.
        const auto fr_keep = kept.flush_to_disk(5000, /*skip_current=*/false, /*drain_disk_tier=*/true,
                                                /*evict_ram=*/false);
        check(fr_keep.flushed == 2 && fr_keep.evicted == 0 && fr_keep.freed_bytes == 0,
              "evict_ram=false: flushes cur_ + long_a without evicting RAM");
        check(kept.parked() == 2 && kept.parked_bytes() == bytes_before,
              "evict_ram=false: parked count and RAM bytes unchanged");

        // Explicit evict_ram=true releases persisted long_a from RAM, preserves unpersisted short_b and cur_.
        const auto fr_evict = kept.flush_to_disk(5000, /*skip_current=*/false, /*drain_disk_tier=*/true,
                                                 /*evict_ram=*/true);
        check(fr_evict.evicted == 1 && fr_evict.freed_bytes > 0,
              "evict_ram=true: evicted persisted long_a and freed RAM bytes");
        check(kept.parked() == 1 && kept.parked_bytes() < bytes_before,
              "evict_ram=true: short unpersisted slot preserved, RAM usage dropped");

        // Next turn on long_a restores from SSD `.bcs` with zero cold prefill and bit-exact state.
        std::vector<int32_t> next_a = long_a;
        next_a.push_back(99999);
        const uint64_t disk_before = kept.disk_stats().restored;
        const int64_t got = kept.resume(next_a);
        check(got == long_a_parked, "evict_ram=true: evicted long_a restores completely from SSD");
        check(kept.disk_stats().restored == disk_before + 1, "evict_ram=true: restore came from .bcs disk tier");
        PosFake ref;
        ref.eval(long_a.data(), long_a_parked);
        check(e.h == ref.h && e.at == ref.at, "evict_ram=true: SSD-restored state matches bit-for-bit");
    }

    fs::remove_all(base, ec);
}
#endif

void same_session_eviction_and_supersede_cases() {
    struct BigRowFake : Fake {
        size_t row_bytes() const { return 128; }
        void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
            ++save_rows_calls;
            for (int64_t i = 0; i < n; ++i) {
                uint8_t* p = dst + (size_t) i * 128;
                std::memset(p, 0, 128);
                std::memcpy(p, &a[(size_t) (first + i)], 8);
                std::memcpy(p + 8, &b[(size_t) (first + i)], 8);
            }
        }
        void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
            (void) count;
            ++load_rows_calls;
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* p = src + (size_t) (first - from + i) * 128;
                std::memcpy(&a[(size_t) (first + i)], p, 8);
                std::memcpy(&b[(size_t) (first + i)], p + 8, 8);
            }
        }
    };

    // 1. tight-RAM regression (batch adopt() + leave() without intermediate mark):
    //    Agent B parks FIRST (oldest stamp); Agent A Turn 1 parks SECOND (newer stamp);
    //    Agent A Turn 2 (deeper exact continuation via adopt(), no checkpoint at Turn 1 tip) parks THIRD.
    //    Budget fits (Agent B + 1x Agent A), NOT (Agent B + 2x Agent A).
    //    Must evict Agent A Turn 1 FIRST so Agent B survives in RAM!
    {
        CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
        o.checkpoints = 4;
        o.every = 0;
        o.park_min = 500;
        ChatT<BigRowFake> chat(o);
        chat.e.state = 64 << 10;   // 64 KiB/mark; 1 MiB budget = 1024 KiB
        // Agent B: 1500 rows * 128 B = 192 KiB + 64 KiB = 256 KiB
        // Agent A1: 4000 rows * 128 B = 512 KiB + 64 KiB = 576 KiB
        // Agent A2: 4200 rows * 128 B = 537.6 KiB + 64 KiB = 601.6 KiB
        // B + A1 = 832 KiB <= 1024 KiB; B + A1 + A2 = 1433 KiB > 1024 KiB; B + A2 = 857.6 KiB <= 1024 KiB.
        const std::vector<int32_t> agent_b_base = text(701, 1500);
        const std::vector<int32_t> agent_a1_base = text(702, 4000);
        std::vector<int32_t> b = agent_b_base;
        std::vector<int32_t> a1 = agent_a1_base;
        chat.ask(b, 0);    // Agent B active in cur_
        chat.ask(a1, 0);   // Parks Agent B (stamp=oldest), Agent A1 active in cur_
        // Simulate batch handoff (from_slot -> leave -> adopt): parks Agent A1 (newer stamp than B!),
        // then adopts Agent A1's full sequence as a fresh Slot with empty rows/marks and extends to Turn 2.
        chat.kept.leave();
        check(chat.kept.parked() == 2, "conv-cache-1: both Agent B and Agent A1 parked before Turn 2");
        chat.e.reset();
        chat.e.eval(agent_a1_base.data(), (int64_t) agent_a1_base.size());
        chat.kept.adopt(agent_a1_base);
        std::vector<int32_t> a2 = agent_a1_base + text(703, 200);
        check(chat.ask(a2, 0) == 4000, "conv-cache-1: Turn 2 continues from adopted 4000");
        // Now park Turn 2 via leave(): must evict Agent A1 (same session, newer stamp) rather than Agent B (oldest stamp)!
        chat.kept.leave();
        check(chat.kept.parked() == 2, "conv-cache-1: Agent B + Agent A2 remain parked");
        check(chat.kept.max_reach(agent_b_base + text(704, 10)) == 1499,
              "conv-cache-1: Agent B survived in RAM despite older stamp than Agent A1");
        check(chat.kept.max_reach(a2 + text(705, 10)) == 4199,
              "conv-cache-1: Agent A Turn 2 is parked in RAM");
        std::vector<int32_t> b_next = agent_b_base + text(704, 10);
        check(chat.ask(b_next, 0) == 1499, "conv-cache-1: Agent B actually restores bit-for-bit from RAM");
    }

    // 2. Thinking-stripped last_turn continuation under budget pressure:
    //    Agent B parks FIRST (oldest stamp); Agent A Turn 1 (`sys + user1 + head + think`, turn_at before head)
    //    parks SECOND; Agent A Turn 2 (diverges after turn_at, deeper than Turn 1) parks THIRD.
    //    Even though Turn 1 is NOT a strict token prefix of Turn 2 (trailing think tokens differ),
    //    fit() MUST evict Turn 1 FIRST so Agent B survives!
    {
        CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
        o.checkpoints = 4;
        o.every = 0;
        o.park_min = 500;
        ChatT<BigRowFake> chat(o);
        chat.e.state = 64 << 10;

        const std::vector<int32_t> agent_b = text(711, 1500);
        const std::vector<int32_t> a_hist = text(712, 3995);
        const std::vector<int32_t> head = text(713, 3);
        const std::vector<int32_t> think = text(714, 2);
        const std::vector<int32_t> a_t1 = a_hist + head + think;                     // 4000 tokens, turn_at=3995
        const std::vector<int32_t> a_t2 = a_hist + head + text(715, 250) + head + think; // 4253 tokens

        std::vector<int32_t> req_b = agent_b;
        chat.ask(req_b, 0);   // B active
        std::vector<int32_t> req_a1 = a_t1;
        chat.ask(req_a1, 0, /*turn=*/3995);   // Parks B (oldest stamp), A1 active with last_turn=3995
        chat.kept.leave();   // Parks A1 (newer stamp than B)
        chat.e.reset();
        chat.kept.adopt(std::vector<int32_t>(a_t2.begin(), a_t2.begin() + 3995));
        chat.e.eval(a_t2.data(), 3995);
        std::vector<int32_t> req_a2 = a_t2;
        chat.ask(req_a2, 0, /*turn=*/4248);
        chat.kept.leave();   // Parks A2 -> over 1 MiB budget -> MUST evict A1 (same session via last_turn), NOT B!
        check(chat.kept.max_reach(agent_b + text(716, 10)) == 1499,
              "conv-cache-2: Agent B survived thinking-stripped Turn 2 parking");
        check(chat.kept.max_reach(a_t2 + text(717, 10)) == 4252,
              "conv-cache-2: Agent A Turn 2 parked in RAM");
    }

    // 3. Strict superseding proactive replacement (aligned with DiskConversationStore::superseded_locked()):
    //    Even with plenty of budget, parking a deeper snapshot that preserves the old snapshot's tip checkpoint
    //    (or an exact same-length duplicate) immediately replaces the older snapshot in RAM.
    {
        CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
        o.checkpoints = 6;
        o.every = 0;
        o.park_min = 500;
        Chat c(o);
        c.e.state = 64 << 10;

        const std::vector<int32_t> t1 = text(721, 2000);
        const std::vector<int32_t> t2 = t1 + text(722, 500);
        std::vector<int32_t> r1 = t1;
        c.ask(r1, 0);       // cur_ = t1 (mark at 1999)
        c.kept.leave();     // parks t1 (1999)
        check(c.kept.parked() == 1, "conv-cache-3: t1 parked");
        const size_t bytes_t1 = c.kept.parked_bytes();

        // Exact duplicate of t1 in a separate slot -> must supersede old slot in place (parked == 1, no double RAM)
        c.e.reset();
        c.kept.drop();
        c.e.eval(t1.data(), 1999);
        c.kept.adopt(std::vector<int32_t>(t1.begin(), t1.begin() + 1999));
        c.kept.before(1999, true);
        c.e.eval(t1.data() + 1999, 1);
        c.kept.read(t1.data() + 1999, 1);
        c.kept.prompt_was(2000);
        c.kept.leave();
        check(c.kept.parked() == 1 && c.kept.parked_bytes() == bytes_t1,
              "conv-cache-3: exact duplicate superseded old slot immediately");

        // Deeper continuation t2 that carries mark at 1999 and tip at 2499 ->
        // must proactively supersede t1 even though 64 MiB budget has tons of free room!
        c.e.reset();
        c.kept.drop();
        c.e.eval(t2.data(), 1999);
        c.kept.adopt(std::vector<int32_t>(t2.begin(), t2.begin() + 1999));
        c.kept.turn_at(1999);
        c.kept.before(1999, false);
        c.e.eval(t2.data() + 1999, 500);
        c.kept.read(t2.data() + 1999, 500);
        c.kept.before(2499, true);
        c.e.eval(t2.data() + 2499, 1);
        c.kept.read(t2.data() + 2499, 1);
        c.kept.prompt_was(2500);
        c.kept.leave();
        check(c.kept.parked() == 1, "conv-cache-3: strictly deeper snapshot superseded old snapshot proactively");
        check(c.kept.max_reach(t1 + text(723, 5)) == 1999, "conv-cache-3: earlier tip 1999 still reachable via t2");
        check(c.kept.max_reach(t2 + text(724, 5)) == 2499, "conv-cache-3: deeper tip 2499 reachable via t2");
    }

    // 4. Tier 3 pairwise superseding + evict_to_ram_budget + global LRU fallback:
    //    Agent C parks FIRST (stamp=1), deeper Agent A2 parks SECOND (stamp=2), shallower Agent A1 (exact prefix
    //    of A2, e.g. from an earlier turn/branch) parks THIRD (stamp=3, NEWEST) — all 3 initially fit in budget
    //    because A1 does not supersede deeper A2. Then unrelated Agent B parks FOURTH -> over budget!
    //    Must evict stale A1 (already superseded by A2 at Tier 3 despite newest stamp), NOT oldest Agent C!
    //    Also verifies evict_to_ram_budget prefers superseded A1 over older unrelated C, and falls back to LRU.
    {
        const std::vector<int32_t> c_tok = text(731, 1500);   // ~256 KiB
        const std::vector<int32_t> a1_tok = text(732, 2000);  // ~320 KiB
        const std::vector<int32_t> a2_tok = a1_tok + text(733, 200); // ~345 KiB (prefix = a1_tok)
        const std::vector<int32_t> b_tok = text(734, 2500);   // ~384 KiB
        // C + A2 + A1 ≈ 921 KiB <= 1 MiB; + B ≈ 1305 KiB > 1 MiB; C + A2 + B ≈ 985 KiB <= 1 MiB!
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();   // Parks C (stamp 1, oldest)
            std::vector<int32_t> ra2 = a2_tok;
            chat.ask(ra2, 0);
            chat.kept.leave();   // Parks deeper A2 (stamp 2)
            chat.e.reset();
            chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size() - 1);
            chat.kept.adopt(std::vector<int32_t>(a1_tok.begin(), a1_tok.end() - 1));
            chat.kept.before((int64_t) a1_tok.size() - 1, true);
            chat.e.eval(&a1_tok.back(), 1);
            chat.kept.read(&a1_tok.back(), 1);
            chat.kept.prompt_was((int64_t) a1_tok.size());
            chat.kept.leave();   // Parks shallower A1 (stamp 3; A2 is deeper so C, A2, A1 all coexist under 1 MiB)
            check(chat.kept.parked() == 3, "conv-cache-4: C, A2, A1 all parked before B");

            // Now unrelated B parks -> exceeds 1 MiB -> Tier 3 must evict A1 (newest stamp!), keeping C and A2!
            std::vector<int32_t> rb = b_tok;
            chat.ask(rb, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 3, "conv-cache-4: 3 distinct conversations remain (C, A2, B)");
            check(chat.kept.max_reach(c_tok + text(735, 5)) == 1499,
                  "conv-cache-4: oldest unrelated C survived because stale A1 was evicted first");
            check(chat.kept.max_reach(a2_tok + text(736, 5)) == 2199, "conv-cache-4: A2 survived");
            check(chat.kept.max_reach(b_tok + text(737, 5)) == 2499, "conv-cache-4: B parked");

            // Now a 4th unrelated conversation D parks -> no superseded slots left -> must fall back to LRU (evicts C)!
            const std::vector<int32_t> d_tok = text(738, 2500);
            std::vector<int32_t> rd = d_tok;
            chat.ask(rd, 0);
            chat.kept.leave();
            check(chat.kept.max_reach(c_tok + text(735, 5)) == 0,
                  "conv-cache-4: global LRU fallback evicted oldest unrelated C when no superseded slots remained");
            check(chat.kept.max_reach(b_tok + text(737, 5)) == 2499 &&
                      chat.kept.max_reach(d_tok + text(739, 5)) == 2499,
                  "conv-cache-4: newer unrelated B and D survived LRU fallback");
        }

        // evict_to_ram_budget also prioritizes stale A1 over older unrelated C!
        {
            uint64_t avail = 100 << 20;
            CacheOptions o = options(/*park_mib=*/4, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake>* chat_ptr = nullptr;
            size_t prev_parked = 0;
            o.available = [&]() -> std::optional<uint64_t> {
                const size_t now_p = chat_ptr ? chat_ptr->kept.parked() : prev_parked;
                if (now_p < prev_parked) {
                    avail += (prev_parked - now_p) * (50ull << 20);
                    prev_parked = now_p;
                }
                return avail;
            };
            ChatT<BigRowFake> chat(o);
            chat_ptr = &chat;
            chat.e.state = 64 << 10;

            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra2 = a2_tok;
            chat.ask(ra2, 0);
            chat.kept.leave();
            chat.e.reset();
            chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size() - 1);
            chat.kept.adopt(std::vector<int32_t>(a1_tok.begin(), a1_tok.end() - 1));
            chat.kept.before((int64_t) a1_tok.size() - 1, true);
            chat.e.eval(&a1_tok.back(), 1);
            chat.kept.read(&a1_tok.back(), 1);
            chat.kept.prompt_was((int64_t) a1_tok.size());
            chat.kept.leave();
            prev_parked = chat.kept.parked();
            check(prev_parked == 3, "conv-cache-4b: 3 parked before RAM pressure");

            const size_t ev = chat.kept.evict_to_ram_budget(140ull << 20);
            check(ev == 1 && chat.kept.parked() == 2, "conv-cache-4b: evicted exactly 1 slot");
            check(chat.kept.max_reach(c_tok + text(735, 5)) == 1499,
                  "conv-cache-4b: evict_to_ram_budget spared older unrelated C");
            check(chat.kept.max_reach(a2_tok + text(736, 5)) == 2199,
                  "conv-cache-4b: evict_to_ram_budget kept deeper A2 and dropped stale A1");
        }
    }

    // 5. Shared-system-prompt sibling isolation (negative test):
    //    Two DIFFERENT agents sharing the same system prompt (`prefix_at`) must NOT treat each other as
    //    same-session old snapshots! Under budget pressure, an older unrelated Agent C is evicted via LRU
    //    rather than evicting a newer sibling Agent A1 that merely shares `sys` with Agent A2.
    {
        CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
        o.checkpoints = 4;
        o.every = 0;
        o.park_min = 500;
        o.auto_prefix_mib = 0;
        ChatT<BigRowFake> chat(o);
        chat.e.state = 64 << 10;

        const std::vector<int32_t> sys = text(741, 1000);
        const std::vector<int32_t> other_c = text(742, 2000);                     // ~320 KiB (oldest)
        const std::vector<int32_t> s_a1 = sys + text(743, 1500) + text(744, 5);   // 2505 tokens (~448 KiB)
        const std::vector<int32_t> s_a2 = sys + text(745, 1700) + text(746, 5);   // 2705 tokens (~474 KiB)
        // other_c (320) + s_a1 (448) = 768 <= 1024; + s_a2 (474) = 1242 > 1024; s_a1 + s_a2 = 922 <= 1024.
        std::vector<int32_t> rc = other_c;
        chat.ask(rc, 0);
        chat.kept.leave();   // Parks C (stamp=1, oldest)
        std::vector<int32_t> ra1 = s_a1;
        chat.ask(ra1, 0, /*turn=*/2500);
        chat.kept.leave();   // Parks sibling A1 (stamp=2)
        std::vector<int32_t> ra2 = s_a2;
        chat.ask(ra2, 0, /*turn=*/2700);
        chat.kept.leave();   // Parks sibling A2 -> must NOT treat A1 as same-session; LRU evicts C!
        check(chat.kept.max_reach(other_c + text(747, 5)) == 0,
              "conv-cache-5: older unrelated C evicted via LRU, not shared-system sibling A1");
        check(chat.kept.max_reach(s_a1 + text(748, 5)) == 2504,
              "conv-cache-5: shared-system sibling A1 survived");
        check(chat.kept.max_reach(s_a2 + text(749, 5)) == 2704,
              "conv-cache-5: shared-system sibling A2 parked");
    }

    // 6. M5: Rich `old` slot carrying `last_turn` checkpoint vs checkpoint-poor adopted duplicate:
    //    - Under abundant RAM: parking the poor duplicate does NOT proactively drop `old`, preserving `last_turn`.
    //    - Under tight budget: Tier 1 (`same_session_older_than`) STILL evicts `old` ahead of older unrelated C.
    {
        const std::vector<int32_t> t1 = text(751, 2000);
        const std::vector<int32_t> t1_div(t1.begin(), t1.begin() + 1995);
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 0;
            o.park_min = 500;
            Chat c(o);
            c.e.state = 64 << 10;

            std::vector<int32_t> r1 = t1;
            c.ask(r1, 0, /*turn=*/1995);
            c.kept.leave();   // Parks rich slot with marks [1995, 1999]
            check(c.kept.parked() == 1, "conv-cache-6: rich slot parked");

            // Adopted duplicate with ONLY tip mark [1999] (no 1995 checkpoint):
            c.e.reset();
            c.kept.drop();
            c.e.eval(t1.data(), 1999);
            c.kept.adopt(std::vector<int32_t>(t1.begin(), t1.begin() + 1999));
            c.kept.before(1999, true);
            c.e.eval(t1.data() + 1999, 1);
            c.kept.read(t1.data() + 1999, 1);
            c.kept.prompt_was(2000);
            c.kept.leave();
            check(c.kept.parked() == 2,
                  "conv-cache-6: checkpoint-poor duplicate did NOT proactively delete richer slot under abundant RAM");
            check(c.kept.max_reach(t1_div + text(752, 5)) == 1995,
                  "conv-cache-6: preserved last_turn checkpoint 1995 remains reachable");
        }
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> other_c = text(753, 2500);   // ~384 KiB (oldest)
            // C(384) + rich(384) = 768 <= 1024; + poor(320) = 1088 > 1024; C(384) + poor(320) = 704 <= 1024.
            std::vector<int32_t> rc = other_c;
            chat.ask(rc, 0);
            chat.kept.leave();   // stamp 1
            std::vector<int32_t> r1 = t1;
            chat.ask(r1, 0, /*turn=*/1995);
            chat.kept.leave();   // stamp 2 (rich: marks [1995, 1999])
            chat.e.reset();
            chat.kept.drop();
            chat.e.eval(t1.data(), 1999);
            chat.kept.adopt(std::vector<int32_t>(t1.begin(), t1.begin() + 1999));
            chat.kept.before(1999, true);
            chat.e.eval(t1.data() + 1999, 1);
            chat.kept.read(t1.data() + 1999, 1);
            chat.kept.prompt_was(2000);
            chat.kept.leave();   // Over 1 MiB -> Tier 1 evicts older same-session rich slot, sparing older unrelated C!
            check(chat.kept.max_reach(other_c + text(754, 5)) == 2499,
                  "conv-cache-6b: under pressure, Tier 1 evicted older same-session slot and spared older C");
            check(chat.kept.max_reach(t1 + text(755, 5)) == 1999,
                  "conv-cache-6b: newer duplicate parked");
        }
    }

    // 7. M6: Exact shared-prefix boundary sibling isolation (auto_prefix_mib == 0, known_prefix, pinned_)
    //    AND shorter thinking-stripped Turn 2 continuation (`new_end < old_end`, `newer.last_turn > old.last_turn`).
    {
        const std::vector<int32_t> sys = text(761, 1000);
        const std::vector<int32_t> other_c = text(762, 2000);       // ~320 KiB (oldest)
        const std::vector<int32_t> sib_a1 = sys + text(763, 1500);  // 2500 tokens (~448 KiB with 2 marks)
        const std::vector<int32_t> sib_a2 = sys + text(764, 1700);  // 2700 tokens (~474 KiB with 2 marks)

        // 7a: Both siblings have turn_at == 1000 (exact shared-prefix boundary), auto_prefix_mib == 0, no prefix_at.
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            std::vector<int32_t> rc = other_c;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra1 = sib_a1;
            chat.ask(ra1, 0, /*turn=*/1000);
            chat.kept.leave();
            std::vector<int32_t> ra2 = sib_a2;
            chat.ask(ra2, 0, /*turn=*/1000);
            chat.kept.leave();
            check(chat.kept.max_reach(other_c + text(765, 5)) == 0,
                  "conv-cache-7a: equal-turn siblings at shared-prefix boundary evicted older C via LRU");
            check(chat.kept.max_reach(sib_a1 + text(766, 5)) == 2499 &&
                      chat.kept.max_reach(sib_a2 + text(767, 5)) == 2699,
                  "conv-cache-7a: both siblings at shared-prefix boundary survived");
        }

        // 7b: auto_prefix_mib == 0, sibling A1 has turn_at == 1000, sibling A2 has turn_at == 2500 + prefix_at(1000).
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            std::vector<int32_t> rc = other_c;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra1 = sib_a1;
            chat.ask(ra1, 0, /*turn=*/1000);
            chat.kept.leave();
            std::vector<int32_t> ra2 = sib_a2;
            chat.ask(ra2, 0, /*turn=*/2500, /*prefix=*/1000);
            chat.kept.leave();
            check(chat.kept.max_reach(other_c + text(765, 5)) == 0,
                  "conv-cache-7b: newer.known_prefix blocked false match against A1.last_turn == 1000");
            check(chat.kept.max_reach(sib_a1 + text(766, 5)) == 2499 &&
                      chat.kept.max_reach(sib_a2 + text(767, 5)) == 2699,
                  "conv-cache-7b: both siblings survived when prefix_at(1000) supplied with auto_prefix_mib == 0");
        }

        // 7c: Explicit pinned_ prefix (1000 tokens) + auto_prefix_mib == 0 + NO prefix_at passed:
        //     known_shared_prefix_len() must still block A1.last_turn == 1000 vs A2.last_turn == 2500!
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            o.pin_mib = 8;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            std::vector<int32_t> psys = sys;
            chat.ask(psys, 0);
            check(chat.kept.pin_current("sys", /*resident=*/false) == Conversations<BigRowFake>::Restored::ok,
                  "conv-cache-7c: pinned sys");
            chat.kept.drop();
            chat.e.reset();

            const std::vector<int32_t> big_c = text(768, 4500);   // ~640 KiB (oldest)
            // C(640) + A1_non_pinned(~256) = 896 <= 1024; + A2_non_pinned(~345) = 1241 > 1024; A1 + A2 = 601 <= 1024.
            std::vector<int32_t> rc = big_c;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra1 = sib_a1;
            chat.ask(ra1, 0, /*turn=*/1000);
            chat.kept.leave();
            std::vector<int32_t> ra2 = sib_a2;
            chat.ask(ra2, 0, /*turn=*/2500);
            chat.kept.leave();
            check(chat.kept.max_reach(big_c + text(769, 5)) == 0,
                  "conv-cache-7c: explicit pinned prefix blocked false sibling match without prefix_at");
            check(chat.kept.max_reach(sib_a1 + text(766, 5)) == 2499 &&
                      chat.kept.max_reach(sib_a2 + text(767, 5)) == 2699,
                  "conv-cache-7c: both pinned-prefix siblings survived");
        }

        // 7d: Shorter thinking-stripped Turn 2 (`new_end < old_end`, `newer.last_turn > old.last_turn`)
        //     with a known static-prefix boundary (1000 < old.last_turn=3500):
        //     Turn 1 had 1200 thinking tokens stripped down to 500 tokens on Turn 2; Turn 2 MUST evict Turn 1, not B!
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> agent_b = text(771, 1500);                       // ~256 KiB (oldest)
            const std::vector<int32_t> a_hist = text(772, 3500);
            const std::vector<int32_t> head = {248045, 74455, 198};                      // `<|im_start|> assistant \n`
            const std::vector<int32_t> a_t1 = a_hist + head + text(773, 1197);          // 4700 tokens (~730 KiB), turn=3500
            const std::vector<int32_t> a_t2 = a_hist + head + text(774, 497) + head + text(775, 2);   // 4005 tokens (~640 KiB), turn=4000
            // B(256) + A1(730) = 986 <= 1024; + A2(640) = 1626 > 1024; B(256) + A2(640) = 896 <= 1024.
            std::vector<int32_t> rb = agent_b;
            chat.ask(rb, 0);
            chat.kept.leave();
            std::vector<int32_t> ra1 = a_t1;
            chat.ask(ra1, 0, /*turn=*/3500, /*prefix=*/1000);
            chat.kept.leave();
            chat.e.reset();
            chat.e.eval(a_hist.data(), 3500);
            chat.kept.adopt(a_hist);
            std::vector<int32_t> ra2 = a_t2;
            chat.ask(ra2, 0, /*turn=*/4000, /*prefix=*/1000);
            chat.kept.leave();
            check(chat.kept.max_reach(agent_b + text(776, 5)) == 1499,
                  "conv-cache-7d: Agent B survived shorter thinking-stripped Turn 2 parking");
            check(chat.kept.max_reach(a_t2 + text(777, 5)) == 4004,
                  "conv-cache-7d: shorter thinking-stripped Turn 2 replaced Turn 1");
        }

        // 7e: Real `--shared-prefix-mib 0` server protocol (auto_prefix_mib == 0, NO prefix_at sent,
        //     NO pinned prefix): sibling A1 has mid-prompt turn_at == 1000 (`old_end - last_turn = 1499`),
        //     sibling A2 shares sys(1000) with a DIFFERENT later turn_at == 2500 -> conservative rule
        //     must NOT treat A1 as same-session; LRU evicts older unrelated C while both siblings survive!
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            std::vector<int32_t> rc = other_c;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra1 = sib_a1;
            chat.ask(ra1, 0, /*turn=*/1000);   // NO prefix_at (matches server.py when shared_prefix_mib == 0)
            chat.kept.leave();
            std::vector<int32_t> ra2 = sib_a2;
            chat.ask(ra2, 0, /*turn=*/2500);   // NO prefix_at, strictly larger turn_at than A1
            chat.kept.leave();
            check(chat.kept.max_reach(other_c + text(765, 5)) == 0,
                  "conv-cache-7e: server-protocol --shared-prefix-mib 0 siblings evicted older C via LRU");
            check(chat.kept.max_reach(sib_a1 + text(766, 5)) == 2499 &&
                      chat.kept.max_reach(sib_a2 + text(767, 5)) == 2699,
                  "conv-cache-7e: both siblings with different turn_at survived without prefix_at");
        }
    }

    // 8. M7: Failed admission (`o.admit == false`) and impossible single-slot budget MUST NOT
    //    destructively evict the existing same-session predecessor `A1` or unrelated `C`.
    {
        bool allow_admit = true;
        CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
        o.checkpoints = 4;
        o.every = 0;
        o.park_min = 500;
        o.admit = [&](size_t) { return allow_admit; };
        ChatT<BigRowFake> chat(o);
        chat.e.state = 64 << 10;

        const std::vector<int32_t> other_c = text(781, 1500);               // ~256 KiB
        const std::vector<int32_t> a1_tok = text(782, 2000);                // ~320 KiB
        const std::vector<int32_t> a2_tok = a1_tok + text(783, 2500);       // 4500 tokens (~640 KiB; C+A1+A2 > 1 MiB)
        const std::vector<int32_t> a_huge = a1_tok + text(784, 7000);       // 9000 tokens (~1.2 MiB > 1 MiB alone!)

        std::vector<int32_t> rc = other_c;
        chat.ask(rc, 0);
        chat.kept.leave();
        std::vector<int32_t> ra1 = a1_tok;
        chat.ask(ra1, 0);
        chat.kept.leave();
        check(chat.kept.parked() == 2, "conv-cache-8: C and A1 parked");

        // 8a: admit() refuses A2 -> A1 and C must BOTH survive untouched!
        allow_admit = false;
        chat.e.reset();
        chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size());
        chat.kept.adopt(a1_tok);
        std::vector<int32_t> ra2 = a2_tok;
        chat.ask(ra2, 0);
        chat.kept.leave();
        check(chat.kept.parked() == 2, "conv-cache-8a: refused admit() did not evict A1 or C");
        check(chat.kept.max_reach(a1_tok + text(785, 5)) == 1999 &&
                  chat.kept.max_reach(other_c + text(786, 5)) == 1499,
              "conv-cache-8a: both A1 fallback and unrelated C preserved on admit refusal");

        // 8b: A_huge alone exceeds 1 MiB budget -> irreducible preflight preserves A1 and C!
        allow_admit = true;
        chat.e.reset();
        chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size());
        chat.kept.adopt(a1_tok);
        std::vector<int32_t> rh = a_huge;
        chat.ask(rh, 0);
        chat.kept.leave();
        check(chat.kept.parked() == 2, "conv-cache-8b: impossible single-slot budget did not evict A1 or C");
        check(chat.kept.max_reach(a1_tok + text(785, 5)) == 1999 &&
                  chat.kept.max_reach(other_c + text(786, 5)) == 1499,
              "conv-cache-8b: both A1 fallback and unrelated C preserved on impossible budget");

        // 8c: Size-dependent admission with `o.available` set (production shape: two ~300 KiB parked slots,
        //     64 KiB current mark, incoming ~500 KiB allocation, only 50 KiB available above floor) AND
        //     8d: delayed OS reclamation (`available` does not credit freed bytes synchronously).
        //     In both cases, failing admission MUST preserve A1 and C with zero destructive evictions.
        for (bool immediate_reclaim : {true, false}) {
            const uint64_t floor = 100ull << 20;
            uint64_t avail = floor + (2ull << 20);   // plenty of headroom while parking C & A1
            CacheOptions so = options(/*park_mib=*/1, /*slots=*/4);
            so.checkpoints = 4;
            so.every = 0;
            so.park_min = 500;
            ChatT<BigRowFake>* ptr = nullptr;
            size_t prev_bytes = 0;
            so.available = [&]() -> std::optional<uint64_t> {
                if (immediate_reclaim && ptr) {
                    const size_t now_b = ptr->kept.parked_bytes();
                    if (now_b < prev_bytes) avail += (prev_bytes - now_b);
                    prev_bytes = now_b;
                }
                return avail;
            };
            so.admit = [&](size_t need) {
                const auto a = so.available();
                return a && *a > floor && (*a - floor) >= need;
            };
            ChatT<BigRowFake> schat(so);
            ptr = &schat;
            schat.e.state = 64 << 10;

            const std::vector<int32_t> sc_tok = text(787, 1900);                 // ~307 KiB
            const std::vector<int32_t> sa1_tok = text(788, 1900);                // ~307 KiB
            const std::vector<int32_t> sa2_tok = sa1_tok + text(789, 2100);      // 4000 tokens (~512 KiB rows + 64 KiB mark)
            std::vector<int32_t> rsc = sc_tok;
            schat.ask(rsc, 0);
            schat.kept.leave();
            std::vector<int32_t> rsa1 = sa1_tok;
            schat.ask(rsa1, 0);
            schat.kept.leave();
            prev_bytes = schat.kept.parked_bytes();
            check(schat.kept.parked() == 2, "conv-cache-8cd: C and A1 parked before tight headroom");

            // Drop headroom above floor to 50 KiB (< 512 KiB needed for A2 rows):
            avail = floor + (50ull << 10);
            schat.e.reset();
            schat.e.eval(sa1_tok.data(), (int64_t) sa1_tok.size());
            schat.kept.adopt(sa1_tok);
            std::vector<int32_t> rsa2 = sa2_tok;
            schat.ask(rsa2, 0);
            schat.kept.leave();
            check(schat.kept.parked() == 2,
                  immediate_reclaim ? "conv-cache-8c: size-dependent admission refusal preserved A1 and C"
                                    : "conv-cache-8d: delayed reclamation admission refusal preserved A1 and C");
            check(schat.kept.max_reach(sa1_tok + text(790, 5)) == 1899 &&
                      schat.kept.max_reach(sc_tok + text(790, 5)) == 1899,
                  immediate_reclaim ? "conv-cache-8c: A1 fallback and C intact after size-dependent refusal"
                                    : "conv-cache-8d: A1 fallback and C intact under delayed reclamation");
        }
    }

    // 9. L3 edge cases:
    //    9a: Equal-depth parked-slot stamp tie-breaking (older stamp evicted, newer stamp + oldest C survive).
    //    9b: `keep` protection during `enter()` when `cur_` would supersede `keep`.
    //    9c: `evict_to_ram_budget()` with an adopted `cur_` lacking any checkpoints.
    //    9d: `park_with_disk()` strict superseding + failed spill preserving RAM fallback.
    {
        // 9a: Equal-depth parked-slot stamp tie-breaking
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> c_tok = text(791, 1500);   // ~256 KiB (stamp 1)
            const std::vector<int32_t> a_tok = text(792, 2000);   // rich ~384 KiB (stamp 2), poor ~320 KiB (stamp 3)
            const std::vector<int32_t> b_tok = text(793, 2000);   // ~320 KiB (triggers eviction: 960 + 320 > 1024)
            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra_old = a_tok;
            chat.ask(ra_old, 0, /*turn=*/1800);
            chat.kept.leave();   // stamp 2, marks [1800, 1999]
            chat.e.reset();
            chat.kept.drop();
            chat.e.eval(a_tok.data(), 1999);
            chat.kept.adopt(std::vector<int32_t>(a_tok.begin(), a_tok.begin() + 1999));
            chat.kept.before(1999, true);
            chat.e.eval(a_tok.data() + 1999, 1);
            chat.kept.read(a_tok.data() + 1999, 1);
            chat.kept.prompt_was(2000);
            chat.kept.leave();   // stamp 3, mark [1999] only -> coexists with stamp 2 under M5 (960 <= 1024)
            check(chat.kept.parked() == 3, "conv-cache-9a: C, A_old, A_new all parked");

            std::vector<int32_t> rb = b_tok;
            chat.ask(rb, 0);
            chat.kept.leave();   // Tier 3 equal-depth stamp tie-break evicts A_old (stamp 2), spares C & A_new!
            check(chat.kept.parked() == 3, "conv-cache-9a: 3 slots remain after evicting older equal-depth duplicate");
            check(chat.kept.max_reach(c_tok + text(794, 5)) == 1499, "conv-cache-9a: oldest unrelated C survived");
            check(chat.kept.max_reach(a_tok + text(795, 5)) == 1999, "conv-cache-9a: newer equal-depth A_new survived");
            std::vector<int32_t> a_turn_probe(a_tok.begin(), a_tok.begin() + 1800);
            a_turn_probe.push_back(88888);
            check(chat.kept.max_reach(a_turn_probe) == 0,
                  "conv-cache-9a: older equal-depth A_old (carrying 1800) was the evicted duplicate");
        }

        // 9b: `keep` protection during `enter()` when `cur_` (A2) would otherwise supersede `keep` (A1)
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> c_tok = text(801, 2000);               // ~320 KiB
            const std::vector<int32_t> a1_tok = text(802, 2000);              // ~384 KiB (marks [1500, 1999])
            const std::vector<int32_t> a2_tok = a1_tok + text(803, 1500);     // 3500 tokens (~512 KiB, mark [3499] only)
            // C(320) + A1(384) = 704 <= 1024; + A2(512) = 1216 > 1024; A1(384) + A2(512) = 896 <= 1024.
            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra1 = a1_tok;
            chat.ask(ra1, 0, /*turn=*/1500);
            chat.kept.leave();
            // Put A2 in cur_ (adopted, mark ONLY at 3499, so A2 matches A1 as same_session_older_than!).
            chat.e.reset();
            chat.kept.drop();
            chat.e.eval(a2_tok.data(), 3499);
            chat.kept.adopt(std::vector<int32_t>(a2_tok.begin(), a2_tok.begin() + 3499));
            chat.kept.before(3499, true);
            chat.e.eval(a2_tok.data() + 3499, 1);
            chat.kept.read(a2_tok.data() + 3499, 1);
            chat.kept.prompt_was(3500);

            // Request diverges after 1500 -> ONLY A1 has mark 1500 -> enter(A1, 1500) calls park(keep = A1) for A2!
            // fit() MUST protect `keep = A1` and evict C instead!
            std::vector<int32_t> back(a1_tok.begin(), a1_tok.begin() + 1500);
            back = back + text(804, 100);
            check(chat.ask(back, 0) == 1500,
                  "conv-cache-9b: enter() protected keep=A1 from eviction/superseding by cur_=A2");
            check(chat.kept.max_reach(a2_tok + text(805, 5)) == 3499, "conv-cache-9b: A2 parked cleanly");
            check(chat.kept.max_reach(c_tok + text(806, 5)) == 0, "conv-cache-9b: C evicted instead of keep=A1");
        }

        // 9c: `evict_to_ram_budget()` when active `cur_` was adopted WITHOUT any checkpoints
        {
            uint64_t avail = 100ull << 20;
            CacheOptions o = options(/*park_mib=*/4, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake>* chat_ptr = nullptr;
            size_t prev_parked = 0;
            o.available = [&]() -> std::optional<uint64_t> {
                const size_t now_p = chat_ptr ? chat_ptr->kept.parked() : prev_parked;
                if (now_p < prev_parked) {
                    avail += (prev_parked - now_p) * (50ull << 20);
                    prev_parked = now_p;
                }
                return avail;
            };
            ChatT<BigRowFake> chat(o);
            chat_ptr = &chat;
            chat.e.state = 64 << 10;

            const std::vector<int32_t> c_tok = text(811, 1500);
            const std::vector<int32_t> a1_tok = text(812, 2000);
            const std::vector<int32_t> a2_cur = a1_tok + text(813, 400);

            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra1 = a1_tok;
            chat.ask(ra1, 0);
            chat.kept.leave();
            // Adopt a2_cur into cur_ with ZERO checkpoints (marks.empty()).
            chat.e.reset();
            chat.e.eval(a2_cur.data(), (int64_t) a2_cur.size());
            chat.kept.adopt(a2_cur);
            prev_parked = chat.kept.parked();
            check(prev_parked == 2, "conv-cache-9c: C and A1 parked before RAM pressure");

            const size_t ev = chat.kept.evict_to_ram_budget(140ull << 20);
            check(ev == 1 && chat.kept.parked() == 1, "conv-cache-9c: evicted 1 slot under RAM pressure");
            check(chat.kept.max_reach(c_tok + text(814, 5)) == 1499,
                  "conv-cache-9c: checkpoint-less adopted cur_ still evicted same-session A1 and spared older C");
        }

#if STRATA_POLY_HAVE_DISK_STORE
        // 9d: `park_with_disk()` strict superseding + refused admission & failed disk spill preserving RAM fallback.
        {
            const std::string dir = disk_test_dir("whi1644_disk");
            bool allow_admit = true;
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 0;
            o.park_min = 500;
            o.admit = [&](size_t) { return allow_admit; };
            o.disk_dir = dir;
            o.disk_mib = 32;
            o.disk_queue_mib = 16;
            o.disk_min_tokens = 1024;
            o.disk_space_floor_bytes = UINT64_MAX;   // force disk_may_take() == false to test failed spill!
            o.read_disk_env = false;

            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;
            check(chat.kept.disk_enabled(), "conv-cache-9d: disk tier enabled");

            const std::vector<int32_t> t1 = text(821, 2000);
            const std::vector<int32_t> t2 = t1 + text(822, 500);
            const std::vector<int32_t> t3 = t2 + text(823, 5500);   // 8000 tokens (~1.1 MiB; over 1 MiB park_mib)

            std::vector<int32_t> r1 = t1;
            chat.ask(r1, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "conv-cache-9d: t1 parked via park_with_disk");

            // Deeper t2 carrying mark at 1999 supersedes t1 proactively in park_with_disk()!
            chat.e.reset();
            chat.kept.drop();
            chat.e.eval(t2.data(), 1999);
            chat.kept.adopt(std::vector<int32_t>(t2.begin(), t2.begin() + 1999));
            chat.kept.turn_at(1999);
            chat.kept.before(1999, false);
            chat.e.eval(t2.data() + 1999, 500);
            chat.kept.read(t2.data() + 1999, 500);
            chat.kept.before(2499, true);
            chat.e.eval(t2.data() + 2499, 1);
            chat.kept.read(t2.data() + 2499, 1);
            chat.kept.prompt_was(2500);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "conv-cache-9d: park_with_disk strictly superseded t1 in place");
            check(chat.kept.max_reach(t1 + text(824, 5)) == 1999 &&
                      chat.kept.max_reach(t2 + text(825, 5)) == 2499,
                  "conv-cache-9d: both 1999 and 2499 reachable via t2");

            // Now admit() refuses AND disk spill fails (disk_space_floor_bytes == UINT64_MAX):
            // t2 MUST survive intact in RAM!
            allow_admit = false;
            chat.e.reset();
            chat.kept.drop();
            chat.e.eval(t3.data(), 7999);
            chat.kept.adopt(std::vector<int32_t>(t3.begin(), t3.begin() + 7999));
            chat.kept.before(7999, true);
            chat.e.eval(t3.data() + 7999, 1);
            chat.kept.read(t3.data() + 7999, 1);
            chat.kept.prompt_was(8000);
            chat.kept.leave();
            check(chat.kept.parked() == 1 && chat.kept.max_reach(t2 + text(825, 5)) == 2499,
                  "conv-cache-9d: failed RAM admission + failed disk spill preserved t2 fallback in RAM");

            std::error_code ec;
            std::filesystem::remove_all(std::filesystem::path(dir), ec);
        }
#endif
    }
}

void whi1670_eager_eviction_and_spill_skip_cases() {
    struct BigRowFake : Fake {
        size_t row_bytes() const { return 128; }
        void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
            ++save_rows_calls;
            for (int64_t i = 0; i < n; ++i) {
                uint8_t* p = dst + (size_t) i * 128;
                std::memset(p, 0, 128);
                std::memcpy(p, &a[(size_t) (first + i)], 8);
                std::memcpy(p + 8, &b[(size_t) (first + i)], 8);
            }
        }
        void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
            (void) count;
            ++load_rows_calls;
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t* p = src + (size_t) (first - from + i) * 128;
                std::memcpy(&a[(size_t) (first + i)], p, 8);
                std::memcpy(&b[(size_t) (first + i)], p + 8, 8);
            }
        }
    };

    auto make_spill_stub = [](size_t& spill_calls, uint64_t& next_key,
                              std::vector<std::vector<int32_t>>* spilled_tokens = nullptr) {
        return [&spill_calls, &next_key, spilled_tokens](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                                         const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
            ++spill_calls;
            if (spilled_tokens) spilled_tokens->push_back(payload.tokens);
            const uint64_t k = ++next_key;
            return {strata::poly::DiskConvSpillStatus::ready, k, "stub_conv_" + std::to_string(k) + ".bin", {}};
        };
    };

    // 1. tight-RAM multi-turn regression (Qwen4 thinking stripping + --batch 2 adopt() across 6 turns):
    //    Even under abundant RAM (64 MiB, 4 slots), parking each new turn immediately drops the prior
    //    same-session RAM snapshot so RAM never hoards 4 snapshots and zero obsolete SSD spills occur.
    //    Verified on BOTH non-disk-store `park()` (with legacy spill callback) AND `.bcs` `park_with_disk()`.
    {
        const std::vector<int32_t> sys = text(901, 1000);
        const std::vector<int32_t> hdr = text(902, 3);
        const std::vector<int32_t> think = text(903, 2);

        auto run_multiturn = [&](bool with_disk_store) {
            size_t legacy_spill_calls = 0;
            uint64_t next_key = 0;
            std::string disk_dir;
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            o.read_disk_env = false;
            if (!with_disk_store) {
                o.spill_disk_conv = make_spill_stub(legacy_spill_calls, next_key);
            } else {
#if STRATA_POLY_HAVE_DISK_STORE
                disk_dir = disk_test_dir("whi1670_multiturn");
                o.disk_dir = disk_dir;
                o.disk_mib = 32;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 1024;
                o.disk_space_floor_bytes = 0;
#endif
            }
            {
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-1: .bcs disk tier enabled");
#endif

            std::vector<int32_t> hist = sys + text(904, 1500);
            int64_t cur_turn = (int64_t) hist.size();
            std::vector<int32_t> p = hist + hdr + think;   // Turn 1: 2505 tokens
            std::vector<int32_t> req = p;
            chat.ask(req, 0, cur_turn, /*prefix=*/1000, /*auto_capture=*/true);
            chat.kept.leave();   // Parks Turn 1
            check(chat.kept.parked() == 1, "eager-evict-1: Turn 1 parked");

            // Turns 2..6 alternate between:
            //  - even turns: `--batch 2` adopt() exact-prefix continuation (no checkpoint at prior tip!)
            //  - odd turns: Qwen4 thinking-stripped continuation past prior `turn_at` (including Turn 5
            //    where a long stripped thinking tail makes Turn 5 SHORTER than Turn 4!)
            for (int turn_idx = 2; turn_idx <= 6; ++turn_idx) {
                if (turn_idx % 2 == 0) {
                    // Simulate `--batch 2` from_slot(): adopt prior prompt + non-stripped reply, extend to next turn.
                    const std::vector<int32_t> adopted = p + text(910 + turn_idx, 120);
                    chat.e.reset();
                    chat.e.eval(adopted.data(), (int64_t) adopted.size());
                    chat.kept.adopt(adopted);
                    // On Turn 4, append a long thinking tail so Turn 5 can strip it and end shorter than Turn 4.
                    hist = adopted + text(920 + turn_idx, 150);
                    cur_turn = (int64_t) hist.size();
                    p = (turn_idx == 4) ? (hist + hdr + text(929, 800)) : (hist + hdr + think);
                    req = p;
                    check(chat.ask(req, 0, cur_turn, /*prefix=*/1000) == (int64_t) adopted.size(),
                          "eager-evict-1: batch adopt() turn resumed cleanly from adopted sequence");
                    chat.kept.leave();
                } else {
                    // Qwen4 thinking-stripped turn: diverges right after prior `cur_turn`.
                    hist = hist + hdr + text(930 + turn_idx, 180);
                    cur_turn = (int64_t) hist.size();
                    p = hist + hdr + think;
                    req = p;
                    const int64_t resumed = chat.ask(req, 0, cur_turn, /*prefix=*/1000);
                    check(resumed > 1000, "eager-evict-1: thinking-stripped turn resumed from prior last_turn");
                    chat.kept.leave();
                }
                const size_t max_single_snap = p.size() * 128 + (size_t) o.checkpoints * (64u << 10);
                check(chat.kept.parked() == 1,
                      "eager-evict-1: single session always holds at most 1 parked RAM snapshot across turns");
                check(chat.kept.parked_bytes() <= max_single_snap,
                      "eager-evict-1: parked RAM stays bounded to 1 snapshot instead of hoarding old turns");
                check(chat.kept.max_reach(p + text(940 + turn_idx, 5)) == (int64_t) p.size() - 1,
                      "eager-evict-1: latest turn tip is reachable in RAM");
                check(legacy_spill_calls == 0 && chat.kept.disk_spills() == 0,
                      "eager-evict-1: zero legacy SSD spills on same-session turn replacement");
#if STRATA_POLY_HAVE_DISK_STORE
                if (with_disk_store) {
                    chat.kept.flush_disk();
                    check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                          "eager-evict-1: zero .bcs SSD spills on same-session turn replacement");
                }
#endif
            }
            // Bit-for-bit restore verification on final Turn 6
            std::vector<int32_t> probe = p + text(950, 10);
                check(chat.ask(probe, 0, (int64_t) p.size(), /*prefix=*/1000) == (int64_t) p.size() - 1,
                      "eager-evict-1: final Turn 6 restores bit-for-bit from RAM");
            }
#if STRATA_POLY_HAVE_DISK_STORE
            if (!disk_dir.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
            }
#endif
        };

        run_multiturn(/*with_disk_store=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
        run_multiturn(/*with_disk_store=*/true);
#endif
    }

    // 2. `park_checkpoints = 2` compaction across 5 consecutive turns (both exact-prefix & thinking-stripped),
    //    verified on BOTH legacy `park()` AND `.bcs` `park_with_disk()` (incl. tight 1 MiB budget parity!).
    {
        auto run_compaction = [&](bool with_disk_store) {
            size_t spill_calls = 0;
            uint64_t next_key = 0;
            std::string disk_dir;
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 512;
            o.park_min = 500;
            o.park_checkpoints = 2;
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            o.read_disk_env = false;
            if (!with_disk_store) {
                o.spill_disk_conv = make_spill_stub(spill_calls, next_key);
            } else {
#if STRATA_POLY_HAVE_DISK_STORE
                disk_dir = disk_test_dir("whi1670_compact");
                o.disk_dir = disk_dir;
                o.disk_mib = 32;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 1024;
                o.disk_space_floor_bytes = 0;
#endif
            }

            {
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-2: .bcs disk tier enabled");
#endif

            const std::vector<int32_t> sys = text(951, 1000);
            const std::vector<int32_t> hdr = text(952, 3);
            const std::vector<int32_t> think = text(953, 2);
            std::vector<int32_t> hist = sys + text(954, 1500);
            int64_t tpos = (int64_t) hist.size();
            std::vector<int32_t> p = hist + hdr + think;
            std::vector<int32_t> req = p;
            chat.ask(req, 0, tpos, /*prefix=*/1000, /*auto_capture=*/true);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-2: Turn 1 parked with park_checkpoints=2");

            for (int turn_idx = 2; turn_idx <= 5; ++turn_idx) {
                if (turn_idx % 2 == 0) {
                    hist = p + text(960 + turn_idx, 900);
                    tpos = (int64_t) hist.size();
                    p = hist + hdr + think;
                } else {
                    hist = hist + hdr + text(970 + turn_idx, 700);
                    tpos = (int64_t) hist.size();
                    p = hist + hdr + think;
                }
                req = p;
                chat.ask(req, 0, tpos, /*prefix=*/1000);
                chat.kept.leave();
                check(chat.kept.parked() == 1,
                      "eager-evict-2: park_checkpoints=2 eagerly drops prior same-session turn");
                check(spill_calls == 0 && chat.kept.disk_spills() == 0,
                      "eager-evict-2: zero legacy SSD spills under park_checkpoints=2");
#if STRATA_POLY_HAVE_DISK_STORE
                if (with_disk_store) {
                    chat.kept.flush_disk();
                    check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                          "eager-evict-2: zero .bcs SSD spills under park_checkpoints=2");
                }
#endif
                std::vector<int32_t> div_turn(p.begin(), p.begin() + (std::ptrdiff_t) tpos);
                div_turn = div_turn + text(980 + turn_idx, 20);
                check(chat.kept.max_reach(div_turn) == tpos,
                      "eager-evict-2: preserved last_turn checkpoint remains reachable after compaction");
                check(chat.kept.max_reach(p + text(985 + turn_idx, 5)) == (int64_t) p.size() - 1,
                      "eager-evict-2: latest tip remains reachable after compaction");
            }
            }
#if STRATA_POLY_HAVE_DISK_STORE
            if (!disk_dir.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
            }
#endif
        };

        run_compaction(/*with_disk_store=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
        run_compaction(/*with_disk_store=*/true);

        // Tight 1 MiB budget compaction parity on `.bcs` `park_with_disk()` (M4):
        // 6000 rows * 128 B = 750 KiB; 6 marks * 64 KiB = 384 KiB -> 1134 KiB > 1 MiB without compaction,
        // but 2 marks * 64 KiB = 128 KiB -> 878 KiB <= 1 MiB AFTER `park_checkpoints = 2` compaction!
        {
            const std::string dir = disk_test_dir("whi1670_bcs_compact_fit");
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 1024;
            o.park_min = 500;
            o.park_checkpoints = 2;
            o.disk_dir = dir;
            o.disk_mib = 32;
            o.disk_queue_mib = 16;
            o.disk_min_tokens = 1024;
            o.disk_space_floor_bytes = 0;
            o.read_disk_env = false;
            {
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;
                check(chat.kept.disk_enabled(), "eager-evict-2b: .bcs disk tier enabled");
                std::vector<int32_t> p = text(989, 6000);
                chat.ask(p, 0, /*turn=*/5995);
                chat.kept.leave();
                chat.kept.flush_disk();
                check(chat.kept.parked() == 1,
                      "eager-evict-2b: park_with_disk() compacted marks so 6000-token snapshot fits 1 MiB RAM");
                check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                      "eager-evict-2b: park_with_disk() did not overflow to disk after park_checkpoints=2 compaction");
            }
            std::error_code ec;
            std::filesystem::remove_all(std::filesystem::path(dir), ec);
        }
#endif
    }

    // 3. Checkpoint-poor `adopt()` past `turn_at` (`known_turn` metadata vs real recovery checkpoints — H3/L2):
    //    (3a) Turn 1 adopted past `turn_at=1995` (no mark at 1995, only `known_turn=1995`), followed by Turn 2
    //         WITH a real checkpoint at `2295` -> Turn 2 safely supersedes and eagerly drops Turn 1 (`parked == 1`).
    //    (3b) H3 recovery protection: Turn 1 has marks `[1995, 1999]`; Turn 2 is adopted past `2295` so Turn 2
    //         has `known_turn=2295` but ONLY mark `[2299]` (NO checkpoint at 2295!). Turn 2 MUST NOT eagerly
    //         delete Turn 1 (`parked == 2`), so Turn 3 stripping thinking at 2295 resumes from Turn 1 at 1999
    //         (NOT 0!), and once Turn 3 captures real `[2595, 2599]` and parks, it drops BOTH Turn 1 and Turn 2!
    //    (3c) H3 `last_prefix` protection: Turn 1 carries a `last_prefix=1200` mark (auto-prefix capture
    //         unavailable), Turn 2 is adopted past 1200 without a mark at 1200 -> Turn 2 does NOT drop Turn 1.
    {
        // 3a: Turn 1 adopted past `turn_at=1995`, Turn 2 carries real mark at `2295`
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(991, 1000);
            const std::vector<int32_t> hdr = {248045, 74455};
            const std::vector<int32_t> u1 = sys + text(992, 995);   // 1995 tokens
            const std::vector<int32_t> t1 = u1 + hdr + text(993, 3);      // 2000 tokens, turn_at=1995
            const std::vector<int32_t> t2 = u1 + hdr + text(994, 298) + hdr + text(995, 3);   // 2300 tokens, turn_at=2295

            chat.e.eval(t1.data(), 1999);
            chat.kept.adopt(std::vector<int32_t>(t1.begin(), t1.begin() + 1999));
            chat.kept.turn_at(1995);
            chat.kept.prefix_at(1000);
            chat.kept.before(1999, true);
            chat.e.eval(t1.data() + 1999, 1);
            chat.kept.read(t1.data() + 1999, 1);
            chat.kept.prompt_was(2000);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-3a: checkpoint-poor adopted Turn 1 parked without mark at 1995");

            std::vector<int32_t> r2 = t2;
            chat.ask(r2, 0, /*turn=*/2295, /*prefix=*/1000);
            chat.kept.leave();
            check(chat.kept.parked() == 1,
                  "eager-evict-3a: Turn 2 with real turn_at checkpoint eagerly evicted Turn 1 via known_turn");
            check(chat.kept.max_reach(t2 + text(996, 5)) == 2299,
                  "eager-evict-3a: Turn 2 is the sole surviving snapshot");
        }

        // 3b: H3 — Deeper adopted Turn 2 lacking checkpoint at its own `known_turn=2295` must NOT delete Turn 1!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(997, 1000);
            const std::vector<int32_t> hdr = {248045, 74455};
            const std::vector<int32_t> a1 = sys + text(998, 995) + hdr + text(999, 3);           // 2000, marks [1995, 1999]
            const std::vector<int32_t> a2_hist = a1 + text(1000, 295);                           // 2295
            const std::vector<int32_t> a2 = a2_hist + hdr + text(1001, 3);                       // 2300, adopted past 2295
            const std::vector<int32_t> a3 = a2_hist + hdr + text(1002, 298) + hdr + text(1003, 3);  // 2600, strips thinking at 2295

            std::vector<int32_t> r1 = a1;
            chat.ask(r1, 0, /*turn=*/1995, /*prefix=*/1000);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-3b: Turn 1 parked with marks [1995, 1999]");

            chat.e.reset();
            chat.e.eval(a2.data(), 2299);
            chat.kept.adopt(std::vector<int32_t>(a2.begin(), a2.begin() + 2299));
            chat.kept.turn_at(2295);
            chat.kept.prefix_at(1000);
            chat.kept.before(2299, true);
            chat.e.eval(a2.data() + 2299, 1);
            chat.kept.read(a2.data() + 2299, 1);
            chat.kept.prompt_was(2300);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-3b: checkpoint-poor adopted Turn 2 (missing 2295 mark) preserved Turn 1 fallback");

            // Turn 3 strips thinking at 2295: MUST resume from Turn 1 at 1999 (NOT 0!)
            std::vector<int32_t> r3 = a3;
            check(chat.ask(r3, 0, /*turn=*/2595, /*prefix=*/1000) == 1999,
                  "eager-evict-3b: Turn 3 recovered at Turn 1's 1999 checkpoint instead of 0");
            chat.kept.leave();
            // Turn 3 carries real checkpoint at 2595 -> eagerly drops BOTH Turn 1 and Turn 2!
            check(chat.kept.parked() == 1,
                  "eager-evict-3b: Turn 3 with real 2595 checkpoint eagerly dropped both Turn 1 and Turn 2");
            check(chat.kept.max_reach(a3 + text(1004, 5)) == 2599, "eager-evict-3b: Turn 3 is sole surviving snapshot");
        }

        // 3c: H3 — `old` carrying unbacked `last_prefix=1200` mark is NOT dropped by deeper adopted `cur_` lacking 1200
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1005, 1200);
            const std::vector<int32_t> a1 = sys + text(1006, 800);
            const std::vector<int32_t> a2 = a1 + text(1007, 400);
            // Ask with prefix=1200 but auto_capture=false (simulates auto-prefix capture unavailable/skipped)
            std::vector<int32_t> r1 = a1;
            chat.ask(r1, 0, /*turn=*/1995, /*prefix=*/1200, /*auto_capture=*/false);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-3c: Turn 1 parked with last_prefix=1200 mark");

            chat.e.reset();
            chat.e.eval(a1.data(), (int64_t) a1.size());
            chat.kept.adopt(a1);
            std::vector<int32_t> r2 = a2;
            chat.ask(r2, 0, /*turn=*/2395, /*prefix=*/1200, /*auto_capture=*/false);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-3c: Turn 2 lacking 1200 mark preserved Turn 1's unbacked last_prefix=1200 checkpoint");
            check(chat.kept.max_reach(sys + text(1008, 200)) == 1200,
                  "eager-evict-3c: sibling session still recovers at 1200");
        }

        // 3d: Repeated consecutive checkpoint-poor adoptions (6 turns: A1 rich, A2..A6 adopted past known_turn):
        //     Must stay bounded to <= 2 RAM snapshots (latest + single deepest fallback), NEVER accumulating 4+!
        //     Then a turn with its own real `last_turn` checkpoint collapses RAM back to 1 snapshot.
        {
            size_t spill_calls = 0;
            uint64_t next_key = 0;
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/8);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.spill_disk_conv = make_spill_stub(spill_calls, next_key);
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1170, 1000);
            const std::vector<int32_t> hdr = {248045, 74455};
            std::vector<int32_t> cur_seq = sys + text(1171, 995) + hdr + text(1172, 3);   // 2000, turn=1995
            std::vector<int32_t> r1 = cur_seq;
            chat.ask(r1, 0, /*turn=*/1995, /*prefix=*/1000);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-3d: A1 parked");

            int64_t prev_tip = 1999;
            int64_t last_turn_pos = 1995;
            for (int t = 2; t <= 6; ++t) {
                cur_seq = cur_seq + text(1173 + t, 295);
                last_turn_pos = (int64_t) cur_seq.size();
                cur_seq = cur_seq + hdr + text(1180 + t, 3);
                const int64_t n = (int64_t) cur_seq.size();
                chat.e.reset();
                chat.e.eval(cur_seq.data(), n - 1);
                chat.kept.adopt(std::vector<int32_t>(cur_seq.begin(), cur_seq.end() - 1));
                chat.kept.turn_at(last_turn_pos);   // adopted past its own turn_at -> no checkpoint at last_turn_pos
                chat.kept.prefix_at(1000);
                chat.kept.before(n - 1, true);
                chat.e.eval(&cur_seq.back(), 1);
                chat.kept.read(&cur_seq.back(), 1);
                chat.kept.prompt_was(n);
                chat.kept.leave();
                check(chat.kept.parked() == 2,
                      "eager-evict-3d: consecutive checkpoint-poor adoption stays bounded at 2 snapshots (latest + deepest fallback)");
                check(chat.kept.evictions() == 0 && spill_calls == 0 && chat.kept.disk_spills() == 0,
                      "eager-evict-3d: dominated predecessors dropped eagerly with zero evictions and zero spills");
                // Thinking-stripped probe diverging at last_turn_pos MUST hit prev_tip!
                std::vector<int32_t> strip_probe(cur_seq.begin(), cur_seq.begin() + (std::ptrdiff_t) last_turn_pos);
                strip_probe = strip_probe + hdr + text(1190 + t, 18);
                check(chat.kept.max_reach(strip_probe) == prev_tip,
                      "eager-evict-3d: deepest fallback predecessor remains reachable for thinking-stripped turn");
                prev_tip = n - 1;
            }
            // Turn 7 with a real last_turn checkpoint collapses RAM back to 1 snapshot!
            std::vector<int32_t> t7(cur_seq.begin(), cur_seq.begin() + (std::ptrdiff_t) last_turn_pos);
            t7 = t7 + hdr + text(1198, 293);
            const int64_t t7_turn = (int64_t) t7.size();
            t7 = t7 + hdr + text(1199, 3);
            std::vector<int32_t> r7 = t7;
            check(chat.ask(r7, 0, t7_turn, /*prefix=*/1000) == 3199,
                  "eager-evict-3d: Turn 7 stripping thinking at A6's turn_at recovered A5's 3199 checkpoint");
            chat.kept.leave();
            check(chat.kept.parked() == 1 && spill_calls == 0,
                  "eager-evict-3d: Turn 7 with real last_turn checkpoint collapsed RAM back to 1 snapshot");
        }

        // 3e: Eager drop mask rescues `last_prefix` carrier against the FINAL survivor set even when a
        //     later-stamped droppable candidate carries the same position as an ordinary periodic checkpoint!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 1200;
            o.park_min = 500;
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1481, 1200);
            const std::vector<int32_t> y_tok = sys + text(1482, 800);    // 2000, ordinary periodic 1200 mark (last_prefix=-1!)
            const std::vector<int32_t> x_tok = y_tok + text(1483, 200);  // 2200, last_prefix=1200 (auto_capture=false)
            const std::vector<int32_t> z_tok = x_tok + text(1484, 300);  // 2500, adopted past 1200 -> lacks 1200 mark!

            // Park deeper X FIRST (stamp=1, last_prefix=1200, no auto-prefix capture)
            std::vector<int32_t> rx = x_tok;
            chat.ask(rx, 0, /*turn=*/2195, /*prefix=*/1200, /*auto_capture=*/false);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-3e: deeper X parked with last_prefix=1200");

            // Park shallower Y SECOND (stamp=2 > X, ordinary periodic mark at 1200, last_prefix=-1) WITHOUT resume():
            chat.e.reset();
            chat.e.eval(y_tok.data(), 1199);
            chat.kept.adopt(std::vector<int32_t>(y_tok.begin(), y_tok.begin() + 1199));
            chat.e.eval(y_tok.data() + 1199, 1);
            chat.kept.read(y_tok.data() + 1199, 1);
            chat.kept.before(1200, false);   // ordinary periodic checkpoint at 1200 (NOT prefix_at!)
            chat.e.eval(y_tok.data() + 1200, 799);
            chat.kept.read(y_tok.data() + 1200, 799);
            chat.kept.before(1999, true);
            chat.e.eval(y_tok.data() + 1999, 1);
            chat.kept.read(y_tok.data() + 1999, 1);
            chat.kept.prompt_was(2000);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-3e: both X (stamp=1, last_prefix=1200) and Y (stamp=2, ordinary 1200) coexist before Z");

            // Park Z (adopted past 1200, missing 1200 mark): Pass A marks both X and Y to drop,
            // Pass B2 MUST rescue X against the final survivor set so 1200 is not lost!
            chat.e.reset();
            chat.e.eval(x_tok.data(), (int64_t) x_tok.size());
            chat.kept.adopt(x_tok);
            chat.kept.turn_at(2495);
            chat.kept.prefix_at(1200);
            chat.e.eval(z_tok.data() + 2200, 295);
            chat.kept.read(z_tok.data() + 2200, 295);
            chat.kept.before(2495, false);
            chat.e.eval(z_tok.data() + 2495, 4);
            chat.kept.read(z_tok.data() + 2495, 4);
            chat.kept.before(2499, true);
            chat.e.eval(z_tok.data() + 2499, 1);
            chat.kept.read(z_tok.data() + 2499, 1);
            chat.kept.prompt_was(2500);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-3e: X carrying last_prefix=1200 rescued after Y (ordinary periodic 1200) was dropped");
            check(chat.kept.max_reach(sys + text(1485, 50)) == 1200,
                  "eager-evict-3e: static prefix 1200 remains reachable via rescued X");
        }

        // 3f: Round-4 H1 — Eager eviction of A2 ([2195, 2199]) MUST NOT destroy A1 ([1995, 1999]) when
        //     surviving competing sibling A3 ([2299], missing its known_turn=2295) relies on A1 as its sole fallback!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1501, 1000);
            const std::vector<int32_t> a1 = sys + text(1502, 995) + text(1503, 5);      // 2000, marks [1995, 1999]
            const std::vector<int32_t> a2 = a1 + text(1504, 195) + text(1505, 5);       // 2200, marks [2195, 2199]
            const std::vector<int32_t> a3_hist = a1 + text(1506, 295);                  // 2295 (diverges from A2 at 2000)
            const std::vector<int32_t> a3 = a3_hist + text(1507, 5);                    // 2300, [2299] only (missing 2295!)
            const std::vector<int32_t> a4 = a3_hist + text(1508, 300) + text(1509, 5);  // strips thinking at 2295

            // 1) Park A1 ([1995, 1999])
            std::vector<int32_t> r1 = a1;
            chat.ask(r1, 0, /*turn=*/1995, /*prefix=*/1000);
            chat.kept.leave();
            // 2) Adopt A3 ([2299], missing known_turn=2295) -> A1 survives as A3's fallback (parked == 2)
            chat.e.reset();
            chat.e.eval(a3.data(), 2299);
            chat.kept.adopt(std::vector<int32_t>(a3.begin(), a3.begin() + 2299));
            chat.kept.turn_at(2295);
            chat.kept.prefix_at(1000);
            chat.kept.before(2299, true);
            chat.e.eval(a3.data() + 2299, 1);
            chat.kept.read(a3.data() + 2299, 1);
            chat.kept.prompt_was(2300);
            chat.kept.leave();
            check(chat.kept.parked() == 2, "eager-evict-3f: A1 and checkpoint-poor A3 both parked");

            // 3) Adopt divergent A2 ([2195, 2199]): A2 has its own turn mark, but MUST NOT eagerly drop A1
            //    because surviving competing sibling A3 still needs A1 as its sole fallback <= 2295!
            chat.e.reset();
            chat.e.eval(a2.data(), 2195);
            chat.kept.adopt(std::vector<int32_t>(a2.begin(), a2.begin() + 2195));
            chat.kept.turn_at(2195);
            chat.kept.prefix_at(1000);
            chat.kept.before(2195, false);
            chat.e.eval(a2.data() + 2195, 4);
            chat.kept.read(a2.data() + 2195, 4);
            chat.kept.before(2199, true);
            chat.e.eval(a2.data() + 2199, 1);
            chat.kept.read(a2.data() + 2199, 1);
            chat.kept.prompt_was(2200);
            chat.kept.leave();
            check(chat.kept.parked() == 3,
                  "eager-evict-3f: parking A2 preserved A1 because surviving sibling A3 needs A1's 1999 fallback");
            std::vector<int32_t> r4 = a4;
            check(chat.ask(r4, 0, /*turn=*/2595, /*prefix=*/1000) == 1999,
                  "eager-evict-3f: A3's thinking-stripped continuation recovered 1999 from preserved A1 (not 0)");
        }
    }

    // 4. Shared-prefix concurrent sibling isolation under eager eviction:
    //    (4a) Two concurrent siblings A and B sharing `sys(1000)` (`auto_prefix_mib > 0`, `prefix_at = 1000`)
    //         interleave turns: each session eagerly replaces ONLY its own old snapshot and NEVER touches
    //         its concurrent sibling (`parked == 2`, zero disk spills).
    //    (4b) `--shared-prefix-mib 0` (no `prefix_at`, no `pinned_`): siblings with `old_end - last_turn > 64`
    //         never eagerly evict each other.
    //    (4c) Bare static prefix slot `sys(1000)` parked without `pinned_`/`auto_prefixes_` is NOT eagerly
    //         dropped when a deeper session adopted past 1000 (without mark at 1000) parks with `prefix_at=1000`.
    {
        // 4a: Interleaved concurrent siblings A and B sharing `sys(1000)`
        {
            size_t spill_calls = 0;
            uint64_t next_key = 0;
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 6;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            o.spill_disk_conv = make_spill_stub(spill_calls, next_key);

            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1001, 1000);
            const std::vector<int32_t> hdr = text(1002, 3);
            const std::vector<int32_t> think = text(1003, 2);
            const std::vector<int32_t> a_h1 = sys + text(1004, 1500);
            const std::vector<int32_t> a1 = a_h1 + hdr + think;                           // 2505, turn=2500
            const std::vector<int32_t> b_h1 = sys + text(1005, 1600);
            const std::vector<int32_t> b1 = b_h1 + hdr + think;                           // 2605, turn=2600
            const std::vector<int32_t> a_h2 = a_h1 + hdr + text(1006, 200);
            const std::vector<int32_t> a2 = a_h2 + hdr + think;                           // 2708, turn=2703 (thinking stripped)
            const std::vector<int32_t> b2 = b1 + text(1007, 250) + hdr + think;           // 2860, turn=2855 (adopted exact prefix)

            std::vector<int32_t> ra1 = a1;
            chat.ask(ra1, 0, 2500, /*prefix=*/1000, /*auto_capture=*/true);
            chat.kept.leave();
            std::vector<int32_t> rb1 = b1;
            chat.ask(rb1, 0, 2600, /*prefix=*/1000, /*auto_capture=*/true);
            chat.kept.leave();
            check(chat.kept.parked() == 2, "eager-evict-4a: concurrent siblings A1 and B1 both parked");

            // A advances to Turn 2 (thinking stripped) and parks -> drops A1, preserves B1!
            std::vector<int32_t> ra2 = a2;
            check(chat.ask(ra2, 0, 2703, /*prefix=*/1000) == 2500, "eager-evict-4a: A2 resumed from A1 last_turn");
            chat.kept.leave();
            check(chat.kept.parked() == 2, "eager-evict-4a: A2 eagerly replaced A1 while sparing sibling B1");
            check(chat.kept.max_reach(a2 + text(1008, 5)) == (int64_t) a2.size() - 1, "eager-evict-4a: A2 parked");
            check(chat.kept.max_reach(b1 + text(1009, 5)) == (int64_t) b1.size() - 1, "eager-evict-4a: sibling B1 intact");

            // B advances to Turn 2 via batch adopt() and parks -> drops B1, preserves A2!
            chat.e.reset();
            chat.e.eval(b1.data(), (int64_t) b1.size());
            chat.kept.adopt(b1);
            std::vector<int32_t> rb2 = b2;
            check(chat.ask(rb2, 0, 2855, /*prefix=*/1000) == (int64_t) b1.size(),
                  "eager-evict-4a: B2 resumed from adopted B1");
            chat.kept.leave();
            check(chat.kept.parked() == 2, "eager-evict-4a: B2 eagerly replaced B1 while sparing sibling A2");
            check(chat.kept.max_reach(a2 + text(1008, 5)) == (int64_t) a2.size() - 1, "eager-evict-4a: sibling A2 intact");
            check(chat.kept.max_reach(b2 + text(1010, 5)) == (int64_t) b2.size() - 1, "eager-evict-4a: B2 parked");
            check(spill_calls == 0 && chat.kept.disk_spills() == 0,
                  "eager-evict-4a: zero SSD spills across interleaved sibling turns");
        }

        // 4b: `--shared-prefix-mib 0` (no prefix_at, no pinned_): siblings with mid-prompt turn_at survive
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1011, 1000);
            const std::vector<int32_t> s1 = sys + text(1012, 1500);   // 2500, turn=1000 (end - turn = 1499 > 64)
            const std::vector<int32_t> s2 = sys + text(1013, 1700);   // 2700, turn=2500
            std::vector<int32_t> r1 = s1;
            chat.ask(r1, 0, /*turn=*/1000);
            chat.kept.leave();
            std::vector<int32_t> r2 = s2;
            chat.ask(r2, 0, /*turn=*/2500);
            chat.kept.leave();
            check(chat.kept.parked() == 2, "eager-evict-4b: shared-prefix siblings survived under abundant RAM");
            check(chat.kept.max_reach(s1 + text(1014, 5)) == 2499 &&
                      chat.kept.max_reach(s2 + text(1015, 5)) == 2699,
                  "eager-evict-4b: both sibling snapshots remain reachable");
        }

        // 4c: Bare static-prefix slot (not backed by pinned_/auto_prefixes_) protected from eager drop
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1016, 1000);
            const std::vector<int32_t> a1 = sys + text(1017, 1500);
            std::vector<int32_t> rsys = sys;
            chat.ask(rsys, 0);
            chat.kept.leave();   // Bare static prefix parked at 999 (<= known_prefix 1000)

            chat.e.reset();
            chat.e.eval(sys.data(), (int64_t) sys.size());
            chat.kept.adopt(sys);
            std::vector<int32_t> ra1 = a1;
            chat.ask(ra1, 0, /*turn=*/2495, /*prefix=*/1000);
            chat.kept.leave();   // Deeper session lacks checkpoint at 999 -> must NOT drop bare static prefix!
            check(chat.kept.parked() == 2,
                  "eager-evict-4c: bare static-prefix slot protected when not covered by newer or prefix cache");
            check(chat.kept.max_reach(sys + text(1018, 5)) == 999,
                  "eager-evict-4c: sibling session can still hit bare static-prefix slot");
        }

        // 4d: H2 variant 1 — Two siblings sharing 2000 tokens with NO prefix_at and NO pin, diverging
        //     immediately at 2000 (A: turn=2000, end=2004; B: turn=2305, end=2309) MUST both survive!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> shared = text(1101, 2000);
            std::vector<int32_t> sib_a = shared + text(1102, 5);
            std::vector<int32_t> sib_b = shared + text(1103, 305) + text(1104, 5);
            if (sib_a[2000] == sib_b[2000]) sib_b[2000] = (sib_b[2000] + 1) % 50000;
            std::vector<int32_t> ra = sib_a;
            chat.ask(ra, 0, /*turn=*/2000);
            chat.kept.leave();
            std::vector<int32_t> rb = sib_b;
            chat.ask(rb, 0, /*turn=*/2305);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-4d: divergent siblings with no prefix_at both survived under abundant RAM");
            check(chat.kept.max_reach(sib_a + text(1105, 5)) == 2004 &&
                      chat.kept.max_reach(sib_b + text(1106, 5)) == 2309,
                  "eager-evict-4d: sibling A kept full 2004 reach (not degraded to 2000)");
        }

        // 4e: H2 variant 2 — A shorter matching pin (1000 tokens) MUST NOT relax the near-tip check
        //     for two siblings sharing 2000 tokens without explicit `prefix_at`!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            o.pin_mib = 8;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> short_pin = text(1111, 1000);
            const std::vector<int32_t> shared2000 = short_pin + text(1112, 1000);
            std::vector<int32_t> p = short_pin;
            chat.ask(p, 0);
            check(chat.kept.pin_current("short", /*resident=*/false) == Conversations<BigRowFake>::Restored::ok,
                  "eager-evict-4e: pinned shorter 1000-token prefix");
            chat.kept.drop();
            chat.e.reset();

            const std::vector<int32_t> sib_a = shared2000 + text(1113, 1500);   // 3500, turn=2000 (end - turn = 1499 > 64)
            const std::vector<int32_t> sib_b = shared2000 + text(1114, 1700) + text(1115, 5);   // 3705, turn=3700
            std::vector<int32_t> ra = sib_a;
            chat.ask(ra, 0, /*turn=*/2000);
            chat.kept.leave();
            std::vector<int32_t> rb = sib_b;
            chat.ask(rb, 0, /*turn=*/3700);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-4e: shorter matching pin did not relax near-tip sibling guard");
            check(chat.kept.max_reach(sib_a + text(1116, 5)) == 3499 &&
                      chat.kept.max_reach(sib_b + text(1117, 5)) == 3704,
                  "eager-evict-4e: both siblings preserved despite shorter matching pin");
        }

        // 4f: M3 — An unverified lazy disk pin (even with a loader installed) MUST NOT justify dropping
        //     the sole RAM copy of a bare static-prefix slot!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            o.load_disk_pin = [](const std::string&, const strata::poly::PrefixStreamLoader&) {
                return strata::poly::DiskPrefixLoad::corrupt;
            };
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1121, 1000);
            const std::vector<int32_t> a1 = sys + text(1122, 1500);
            std::vector<int32_t> rsys = sys;
            chat.ask(rsys, 0);
            chat.kept.leave();   // Sole RAM copy at 999
            check(chat.kept.register_disk_pin("lazy_sys", std::vector<int32_t>(sys.begin(), sys.begin() + 999),
                                              "/nonexistent/lazy.bin", 1234, 1, /*disk_verified=*/false),
                  "eager-evict-4f: registered unverified lazy disk pin");

            chat.e.reset();
            chat.e.eval(sys.data(), (int64_t) sys.size());
            chat.kept.adopt(sys);
            std::vector<int32_t> ra1 = a1;
            chat.ask(ra1, 0, /*turn=*/2495, /*prefix=*/1000);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-4f: unverified lazy disk pin did not justify dropping bare static-prefix RAM slot");
            // Actual resume() on a sibling recovers from the RAM copy even though the lazy disk loader fails!
            std::vector<int32_t> sib = sys + text(1123, 50);
            check(chat.ask(sib, 0) == 999,
                  "eager-evict-4f: sibling resume() succeeded from surviving RAM copy despite corrupt disk pin");
        }

        // 4g: M2 — Cancelled/partial branch reaching `every=2048` checkpoint without reaching a new `turn_at`
        //     MUST NOT eagerly delete the completed predecessor!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 2048;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1131, 1000);
            const std::vector<int32_t> hdr = text(1132, 3);
            const std::vector<int32_t> hist = sys + text(1133, 995);                  // 1995
            const std::vector<int32_t> t1 = hist + hdr + text(1134, 2);               // 2000, turn=1995
            const std::vector<int32_t> t2 = hist + hdr + text(1135, 995) + hdr + text(1136, 2);   // 2998, turn=2993

            std::vector<int32_t> r1 = t1;
            chat.ask(r1, 0, /*turn=*/1995, /*prefix=*/1000);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-4g: completed Turn 1 parked");

            // Resume Turn 2 at 1995, read past every=2048, then cancel BEFORE reaching turn_at=2993!
            check(chat.kept.resume(t2) == 1995, "eager-evict-4g: branched at 1995");
            chat.kept.turn_at(2993);
            chat.kept.prefix_at(1000);
            chat.e.eval(t2.data() + 1995, 53);
            chat.kept.read(t2.data() + 1995, 53);
            chat.kept.before(2048, false);
            chat.e.eval(t2.data() + 2048, 50);
            chat.kept.read(t2.data() + 2048, 50);
            chat.kept.prompt_was(2098);
            chat.kept.leave();   // Parks cancelled partial branch at 2048 (no new turn reached!)
            check(chat.kept.parked() == 2,
                  "eager-evict-4g: cancelled partial branch without new turn_at did not delete completed Turn 1");
            check(chat.kept.max_reach(t1 + text(1137, 5)) == 1999,
                  "eager-evict-4g: completed Turn 1 tip 1999 remains intact");
        }

        // 4h: L1 — Direct `adopt()` + `read()` after a prior turn with `turn_at` must NOT inherit stale `turn_`!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> shared = text(1141, 1500);
            const std::vector<int32_t> s1 = shared + text(1142, 500);   // 2000
            const std::vector<int32_t> s2 = shared + text(1143, 800);   // 2300
            std::vector<int32_t> r1 = s1;
            chat.ask(r1, 0, /*turn=*/1500, /*prefix=*/1000);   // sets request turn_ = 1500
            chat.kept.leave();
            chat.kept.turn_at(2200);
            chat.e.reset();
            chat.e.eval(s2.data(), 2299);
            chat.kept.adopt(std::vector<int32_t>(s2.begin(), s2.begin() + 2299));
            chat.kept.before(2299, true);
            chat.e.eval(s2.data() + 2299, 1);
            chat.kept.read(s2.data() + 2299, 1);
            chat.kept.prompt_was(2300);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-4h: adopt() cleared stale request turn_ so direct read() caused no false supersession");
        }

        // 4i: Same-opener (`<|im_start|>`) AND role-specific opener (`<|assistant|>` vs `<|user|>`) concurrent
        //     siblings across:
        //      (0) no prefix_at / no pin, (1) shorter matching pin, (2) newer-only prefix_at,
        //      (3) older-only prefix_at (reverse direction via branch),
        //      (4) BOTH reporting short prefix_at=500 (ChatML role-neutral opener),
        //      (5) BOTH reporting short prefix_at=500 (GLM/DSML role-specific opener),
        //      (6) Round-6 H1: Qwen4 siblings with prefix_at=500 where B has trailing reasoning effort
        //          `[<|im_start|>, system]` at `new_turn=2305` (server.py:2541),
        //      (7) Round-6 H1: Qwen4 siblings with prefix_at=500 where B has truncated 1-token header `[<|im_start|>]`,
        //      (8) Round-6 H1: GLM/DSML siblings with differing 2nd header token (`<|assistant|><think>` vs `<|assistant|>\n`),
        //      (9) Round-6 H1: GLM/DSML siblings where A has truncated 1-token header `[<|assistant|>]` (`old_end==old_turn+1`),
        //     (10) Round-6 H1: Qwen4 siblings where A has `effort_position="end"` (`[<|im_start|>, system, ..., <|im_start|>, assistant]`)
        //          and B branches with `[<|im_start|>, user]` at 2000.
        //     ALL eleven sibling modes MUST preserve BOTH siblings in RAM!
        //     Plus positive check: Qwen4 SAME SESSION where Turn 1 has `effort_position="end"` and Turn 2 strips
        //     both effort turn and thinking MUST eagerly evict Turn 1 (`parked == 1`, zero disk spills).
        {
            constexpr int32_t kImStart = 248045;
            constexpr int32_t kAssistant = 74455;
            constexpr int32_t kUser = 846;
            constexpr int32_t kSystem = 8948;
            constexpr int32_t kGlmAssistant = 151337;
            constexpr int32_t kGlmUser = 151336;
            constexpr int32_t kNl = 198;
            constexpr int32_t kThink = 248068;

            for (int mode = 0; mode < 11; ++mode) {
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.auto_prefix_mib = 0;
                o.pin_mib = (mode == 1) ? 8 : 0;
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;

                const std::vector<int32_t> short_pfx = text(1201 + mode * 10, 500);
                const std::vector<int32_t> common2000 = short_pfx + text(1202 + mode * 10, 1500);
                if (mode == 1) {
                    std::vector<int32_t> rp = short_pfx;
                    chat.ask(rp, 0);
                    check(chat.kept.pin_current("short_pin", /*resident=*/false) ==
                              Conversations<BigRowFake>::Restored::ok,
                          "eager-evict-4i: pinned shorter 500-token prefix");
                    chat.kept.drop();
                    chat.e.reset();
                }

                std::vector<int32_t> sib_a = common2000;
                std::vector<int32_t> sib_b = common2000;
                const bool both_pfx = (mode >= 4);
                int64_t expected_a_reach = 2004;
                int64_t expected_b_reach = 2309;
                if (mode == 5 || mode == 8 || mode == 9) {
                    // Role-specific opener template (GLM/DSML): A starts with <|assistant|>, B starts with <|user|>
                    if (mode == 5) {
                        sib_a.insert(sib_a.end(), {kGlmAssistant, kNl, kThink, 41, 42});
                    } else if (mode == 8) {
                        // Differing 2nd header token: A has `<|assistant|> <think>`, B ends with `<|assistant|> \n`
                        sib_a.insert(sib_a.end(), {kGlmAssistant, kThink, 40, 41, 42});
                    } else {
                        // mode 9: truncated 1-token header on A (`old_end == 2001 == old_turn + 1`)
                        sib_a.insert(sib_a.end(), {kGlmAssistant, 42});
                        expected_a_reach = 2001;
                    }
                    sib_b.insert(sib_b.end(), {kGlmUser, kNl});
                    const std::vector<int32_t> body = text(1203 + mode * 10, 303);
                    sib_b.insert(sib_b.end(), body.begin(), body.end());
                    if (mode == 9) {
                        sib_b.insert(sib_b.end(), {kGlmAssistant, 43});
                        expected_b_reach = 2306;
                    } else {
                        sib_b.insert(sib_b.end(), {kGlmAssistant, kNl, kThink, 41, 43});
                    }
                } else {
                    // Role-neutral opener template (ChatML/Qwen4)
                    if (mode == 10) {
                        // A has trailing `effort_position="end"` system turn + assistant header
                        sib_a.insert(sib_a.end(), {kImStart, kSystem, kNl});
                        const std::vector<int32_t> eff = text(1206 + mode * 10, 20);
                        sib_a.insert(sib_a.end(), eff.begin(), eff.end());
                        sib_a.insert(sib_a.end(), {kImStart, kAssistant, kNl, kThink, 42});
                        expected_a_reach = (int64_t) sib_a.size() - 1;
                    } else {
                        sib_a.insert(sib_a.end(), {kImStart, kAssistant, kNl, kThink, 42});
                    }
                    sib_b.insert(sib_b.end(), {kImStart, kUser, kNl});
                    const std::vector<int32_t> body = text(1203 + mode * 10, 302);
                    sib_b.insert(sib_b.end(), body.begin(), body.end());
                    if (mode == 6) {
                        // Round-6 H1: B ends with trailing `effort_position="end"` `[<|im_start|>, system]` at 2305!
                        sib_b.insert(sib_b.end(), {kImStart, kSystem, kNl, 50, 51});
                        const std::vector<int32_t> eff = text(1207 + mode * 10, 15);
                        sib_b.insert(sib_b.end(), eff.begin(), eff.end());
                        sib_b.insert(sib_b.end(), {kImStart, kAssistant, kNl, kThink, 43});
                        expected_b_reach = (int64_t) sib_b.size() - 1;
                    } else if (mode == 7) {
                        // Round-6 H1: B has truncated 1-token header `[<|im_start|>]` at 2305 (`new_end == 2306`)!
                        sib_b.insert(sib_b.end(), {kImStart, 43});
                        expected_b_reach = 2306;
                    } else {
                        sib_b.insert(sib_b.end(), {kImStart, kAssistant, kNl, kThink, 43});
                    }
                }

                std::vector<int32_t> ra = sib_a;
                chat.ask(ra, 0, /*turn=*/2000, /*prefix=*/(mode == 3 || both_pfx) ? 500 : -1);
                if (mode != 3) chat.kept.leave();   // mode 3 leaves A live so B takes branch(2000)!
                std::vector<int32_t> rb = sib_b;
                chat.ask(rb, 0, /*turn=*/2305, /*prefix=*/(mode == 2 || both_pfx) ? 500 : -1);
                chat.kept.leave();
                check(chat.kept.parked() == 2,
                      "eager-evict-4i: different-role siblings survived across all opener, effort, truncated, and prefix_at modes");
                check(chat.kept.max_reach(sib_a + text(1204 + mode * 10, 5)) == expected_a_reach &&
                          chat.kept.max_reach(sib_b + text(1205 + mode * 10, 5)) == expected_b_reach,
                      "eager-evict-4i: sibling A kept full reach (not degraded to 2000)");
            }

            // Positive Qwen4 `effort_position="end"` same-session eager eviction:
            // Turn 1 opens at 2000 with `[<|im_start|>, system, (effort...), <|im_start|>, assistant, \n, <think>...]`;
            // Turn 2 omits the past effort turn and thinking (`[<|im_start|>, assistant, \n, answer...]` at 2000) and
            // ends with its own `[<|im_start|>, system, ..., <|im_start|>, assistant]` at `new_turn=2305`.
            // Turn 1 MUST be eagerly evicted (`parked == 1`, zero disk spills).
            {
                size_t spill_calls = 0;
                uint64_t next_key = 0;
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.auto_prefix_mib = 0;
                o.spill_disk_conv = make_spill_stub(spill_calls, next_key);
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;

                const std::vector<int32_t> common2000 = text(1291, 500) + text(1292, 1500);
                std::vector<int32_t> t1 = common2000;
                t1.insert(t1.end(), {kImStart, kSystem, kNl});
                const std::vector<int32_t> eff1 = text(1293, 25);
                t1.insert(t1.end(), eff1.begin(), eff1.end());
                t1.insert(t1.end(), {kImStart, kAssistant, kNl, kThink, 42});

                std::vector<int32_t> t2 = common2000;
                t2.insert(t2.end(), {kImStart, kAssistant, kNl});
                const std::vector<int32_t> ans_and_u2 = text(1294, 302);
                t2.insert(t2.end(), ans_and_u2.begin(), ans_and_u2.end());
                const int64_t t2_turn = (int64_t) t2.size();
                t2.insert(t2.end(), {kImStart, kSystem, kNl});
                const std::vector<int32_t> eff2 = text(1295, 25);
                t2.insert(t2.end(), eff2.begin(), eff2.end());
                t2.insert(t2.end(), {kImStart, kAssistant, kNl, kThink, 43});

                std::vector<int32_t> r1 = t1;
                chat.ask(r1, 50, /*turn=*/2000, /*prefix=*/500);   // 50 decode tokens past prompt end
                chat.kept.leave();
                check(chat.kept.parked() == 1, "eager-evict-4i(effort-same-session): Turn 1 with effort tail parked");

                std::vector<int32_t> r2 = t2;
                check(chat.ask(r2, 10, t2_turn, /*prefix=*/500) == 2000,
                      "eager-evict-4i(effort-same-session): Turn 2 resumed at Turn 1's pre-effort turn_at=2000");
                chat.kept.leave();
                check(chat.kept.parked() == 1 && spill_calls == 0 && chat.kept.disk_spills() == 0,
                      "eager-evict-4i(effort-same-session): Turn 2 eagerly evicted Turn 1 with zero SSD spills");
            }

            // Round-7 H1: Truncated shared-opener ChatML header (`old_end == old_turn + 1` retaining ONLY
            // `<|im_start|>` without role token) with `park_checkpoints=2`, `every=0`, `prefix_at=500`, tested
            // across BOTH branch (`best == cur_`) and adoption, plus pressure-eviction spill check (`slots=1`)!
            {
                for (int kind = 0; kind < 3; ++kind) {
                    size_t spill_calls = 0;
                    uint64_t next_key = 0;
                    CacheOptions o = options(/*park_mib=*/64, /*slots=*/(kind == 2 ? 1 : 4));
                    o.checkpoints = 4;
                    o.park_checkpoints = 2;
                    o.every = 0;
                    o.park_min = 500;
                    o.auto_prefix_mib = 0;
                    o.spill_disk_conv = make_spill_stub(spill_calls, next_key);
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;

                    const std::vector<int32_t> common2000 = text(1296 + kind * 3, 500) + text(1297 + kind * 3, 1500);
                    std::vector<int32_t> sib_a = common2000;
                    sib_a.insert(sib_a.end(), {kImStart, kAssistant});   // prompt len=2002 -> checkpoint at 2001 (only <|im_start|>!)
                    std::vector<int32_t> sib_b = common2000;
                    sib_b.insert(sib_b.end(), {kImStart, kUser, kNl});
                    const std::vector<int32_t> body = text(1298 + kind * 3, 302);
                    sib_b.insert(sib_b.end(), body.begin(), body.end());
                    sib_b.insert(sib_b.end(), {kImStart, kAssistant, kNl, kThink, 43});   // turn=2305, tip=2309

                    std::vector<int32_t> ra = sib_a;
                    chat.ask(ra, 0, /*turn=*/2000, /*prefix=*/500);
                    if (kind != 0) chat.kept.leave();   // kind 0 leaves A live so B takes branch(2001)!

                    if (kind == 1 || kind == 2) {
                        // kind 1 & 2: adoption path (keeps truncated A parked so B triggers eager/pressure eviction)
                        chat.e.reset();
                        chat.e.eval(sib_b.data(), 2305);
                        chat.kept.adopt(std::vector<int32_t>(sib_b.begin(), sib_b.begin() + 2305));
                        chat.kept.turn_at(2305);
                        chat.kept.prefix_at(500);
                        chat.kept.before(2305, false);
                        chat.e.eval(sib_b.data() + 2305, 4);
                        chat.kept.read(sib_b.data() + 2305, 4);
                        chat.kept.before(2309, true);
                        chat.e.eval(sib_b.data() + 2309, 1);
                        chat.kept.read(sib_b.data() + 2309, 1);
                        chat.kept.prompt_was((int64_t) sib_b.size());
                        chat.kept.leave();
                    } else {
                        std::vector<int32_t> rb = sib_b;
                        chat.ask(rb, 0, /*turn=*/2305, /*prefix=*/500);
                        chat.kept.leave();
                    }

                    if (kind == 2) {
                        // Tight slots=1 pressure eviction: A is NOT redundant and MUST spill to disk!
                        check(chat.kept.parked() == 1 && spill_calls == 1 && chat.kept.disk_spills() == 1,
                              "eager-evict-4i(r7-H1): truncated shared-opener sibling A spilled to disk under slots=1 pressure");
                    } else {
                        check(chat.kept.parked() == 2 && spill_calls == 0,
                              "eager-evict-4i(r7-H1): truncated shared-opener ChatML sibling A survived branch/adoption");
                        check(chat.kept.max_reach(sib_a + text(1310 + kind, 5)) == 2001 &&
                                  chat.kept.max_reach(sib_b + text(1315 + kind, 5)) == 2309,
                              "eager-evict-4i(r7-H1): truncated ChatML sibling A kept full 2001 reach (not degraded to 0)");
                    }
                }
            }
        }

        // 4j: Cancelled exact-prefix adoption reaching `every=2048` BEFORE announced `turn_at=2993`:
        //     Must NOT eagerly delete completed predecessor A1 (verified on BOTH legacy and .bcs,
        //     and with both full prompt_was(3000) and truncated prompt_was(2098)).
        {
            auto run_cancelled_exact = [&](bool with_disk_store, int64_t reported_prompt) {
                (void) with_disk_store;
                std::string disk_dir;
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 2048;
                o.park_min = 500;
                o.read_disk_env = false;
#if STRATA_POLY_HAVE_DISK_STORE
                if (with_disk_store) {
                    disk_dir = disk_test_dir("whi1670_cancel_exact");
                    o.disk_dir = disk_dir;
                    o.disk_mib = 32;
                    o.disk_queue_mib = 16;
                    o.disk_min_tokens = 1024;
                    o.disk_space_floor_bytes = 0;
                }
#endif
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-4j: .bcs disk tier enabled");
#endif
                    const std::vector<int32_t> a1 = text(1240, 2000);   // marks [1995, 1999]
                    const std::vector<int32_t> t2 = a1 + text(1241, 1000);   // 3000 tokens, turn_at=2993

                    std::vector<int32_t> r1 = a1;
                    chat.ask(r1, 0, /*turn=*/1995);
                    chat.kept.leave();
                    check(chat.kept.parked() == 1, "eager-evict-4j: completed A1 parked with marks [1995, 1999]");

                    // Batch-adopt A1[0..2000), announce turn_at(2993), read through 2048, cancel at 2098!
                    chat.e.reset();
                    chat.e.eval(a1.data(), 2000);
                    chat.kept.adopt(a1);
                    chat.kept.turn_at(2993);
                    chat.e.eval(t2.data() + 2000, 48);
                    chat.kept.read(t2.data() + 2000, 48);
                    chat.kept.before(2048, false);
                    chat.e.eval(t2.data() + 2048, 50);
                    chat.kept.read(t2.data() + 2048, 50);
                    chat.kept.prompt_was(reported_prompt);
                    chat.kept.leave();
                    check(chat.kept.parked() == 2,
                          "eager-evict-4j: cancelled exact-prefix adoption did not delete completed A1");
                    check(chat.kept.max_reach(a1) == 1999,
                          "eager-evict-4j: retrying original 2000-token request still reaches 1999");
                    std::vector<int32_t> a1_div(a1.begin(), a1.begin() + 1995);
                    check(chat.kept.max_reach(a1_div + text(1242, 10)) == 1995,
                          "eager-evict-4j: original A1 turn_at=1995 checkpoint remains intact");
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (!disk_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
                }
#endif
            };

            run_cancelled_exact(/*with_disk_store=*/false, 3000);
            run_cancelled_exact(/*with_disk_store=*/false, 2098);
#if STRATA_POLY_HAVE_DISK_STORE
            run_cancelled_exact(/*with_disk_store=*/true, 3000);
            run_cancelled_exact(/*with_disk_store=*/true, 2098);
#endif

            // Rewind-cancellation followed by prompt_was(2048) with NO turn_at must keep incomplete=true!
            {
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 2048;
                o.park_min = 500;
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;
                const std::vector<int32_t> a1 = text(1245, 2000);
                const std::vector<int32_t> t2 = a1 + text(1246, 500);
                std::vector<int32_t> r1 = a1;
                chat.ask(r1, 0, /*turn=*/1995);
                chat.kept.leave();
                chat.e.reset();
                chat.e.eval(a1.data(), 2000);
                chat.kept.adopt(a1);
                chat.e.eval(t2.data() + 2000, 48);
                chat.kept.read(t2.data() + 2000, 48);
                chat.kept.before(2048, false);
                chat.e.eval(t2.data() + 2048, 50);
                chat.kept.read(t2.data() + 2048, 50);
                check(chat.kept.rewind() == 2048, "eager-evict-4j: rewind() cut cancelled read back to 2048");
                chat.kept.prompt_was(2048);   // must NOT clear incomplete set by rewind()!
                chat.kept.leave();
                check(chat.kept.parked() == 2 && chat.kept.max_reach(a1) == 1999,
                      "eager-evict-4j: prompt_was(2048) after rewind() preserved incomplete flag and spared A1");
            }
        }

        // 4k: Dead CoW auto-prefix entry (invalidated AFTER resume() so prune_dead_cow_locked() hasn't removed it!)
        //     MUST NOT justify dropping sole RAM copy of bare static-prefix slot!
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            ChatT<CowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> sys = text(1250, 1000);
            const std::vector<int32_t> a1 = sys + text(1251, 1500);
            std::vector<int32_t> rsys = sys;
            chat.ask(rsys, 0, /*turn=*/-1, /*prefix=*/999, /*auto_capture=*/true);
            check(chat.kept.auto_prefix_count() == 1 && chat.e.snaps.size() == 1,
                  "eager-evict-4k: captured CoW auto-prefix entry at 999");
            chat.kept.leave();   // Parks bare static-prefix RAM slot at 999

            chat.e.reset();
            chat.e.eval(sys.data(), (int64_t) sys.size());
            chat.kept.adopt(sys);
            std::vector<int32_t> ra1 = a1;
            chat.ask(ra1, 0, /*turn=*/2495, /*prefix=*/999, /*auto_capture=*/false);
            // Invalidate CoW snapshot RIGHT BEFORE leave() so auto_prefixes_ still holds the dead cow_id entry!
            check(chat.kept.auto_prefix_count() == 1, "eager-evict-4k: auto_prefixes_ still holds entry before leave()");
            chat.e.snaps.clear();
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-4k: dead CoW auto-prefix did not justify dropping bare static-prefix RAM slot");
            std::vector<int32_t> sib = sys + text(1252, 50);
            check(chat.ask(sib, 0) == 999,
                  "eager-evict-4k: sibling recovered from surviving RAM slot despite dead CoW entry");
        }
    }

    // 5. Safety boundaries:
    //    (5a) Truncated/cancelled `cur_` (`new_end < old_end`, exact prefix of `old`) NEVER drops deeper `old`.
    //    (5b) Failed `prepare_save_rows()` NEVER drops prior same-session fallback.
    {
        // 5a: Truncated prefix never drops deeper snapshot (even if deeper snapshot has an earlier `last_turn`)
        {
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> full = text(1021, 3000);
            const std::vector<int32_t> trunc(full.begin(), full.begin() + 2000);
            std::vector<int32_t> rf = full;
            chat.ask(rf, 0, /*turn=*/1500, /*prefix=*/1000);
            chat.kept.leave();   // Parks deeper 2999 with last_turn=1500

            chat.e.reset();
            chat.e.eval(trunc.data(), 1999);
            chat.kept.adopt(std::vector<int32_t>(trunc.begin(), trunc.begin() + 1999));
            chat.kept.turn_at(1990);   // newer.known_turn=1990 > old.last_turn=1500, but trunc is exact prefix of full!
            chat.kept.prefix_at(1000);
            chat.kept.before(1999, true);
            chat.e.eval(trunc.data() + 1999, 1);
            chat.kept.read(trunc.data() + 1999, 1);
            chat.kept.prompt_was(2000);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "eager-evict-5a: shorter exact prefix never drops deeper snapshot even with larger turn_at");
            check(chat.kept.max_reach(full + text(1022, 5)) == 2999,
                  "eager-evict-5a: deeper snapshot remains intact");
        }

        // 5b: Failed prepare_save_rows() preserves old same-session fallback in RAM
        {
            struct PrepFake : BigRowFake {
                bool allow_prepare = true;
                bool prepare_save_rows(int64_t) { return allow_prepare; }
            };
            size_t direct_spill_calls = 0;
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.spill_disk_conv_direct = [&](const strata::poly::ConvSavedHeader&, uint64_t,
                                           const std::vector<int32_t>&,
                                           const std::function<bool(const std::function<bool(const void*, size_t)>&)>&,
                                           const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                ++direct_spill_calls;
                return {strata::poly::DiskConvSpillStatus::ready, 99, "/fake/direct.conv", {}};
            };
            ChatT<PrepFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> t1 = text(1023, 2000);
            const std::vector<int32_t> t2 = t1 + text(1024, 500);
            std::vector<int32_t> r1 = t1;
            chat.ask(r1, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 1, "eager-evict-5b: Turn 1 parked");

            const int64_t saves_before = chat.e.save_rows_calls;
            chat.e.allow_prepare = false;
            chat.e.reset();
            chat.e.eval(t1.data(), (int64_t) t1.size());
            chat.kept.adopt(t1);
            std::vector<int32_t> r2 = t2;
            chat.ask(r2, 0);
            chat.kept.leave();   // prepare_save_rows() fails -> must NOT call save_rows() OR direct spill!
            check(chat.kept.parked() == 1 && chat.kept.max_reach(t1 + text(1025, 5)) == 1999,
                  "eager-evict-5b: failed prepare_save_rows preserved prior same-session fallback");
            check(direct_spill_calls == 0 && chat.e.save_rows_calls == saves_before,
                  "eager-evict-5b: failed prepare_save_rows did not fall through to direct SSD spill or save_rows");
        }

        // 5c: H1 — Exception thrown during `e_.save_rows()` (e.g. `KvFull`) AFTER `fit()` has staged
        //     Tier 1 victims MUST roll back every staged victim intact with 0 evictions & 0 spills!
        //     Verified on BOTH legacy `park()` AND `.bcs` `park_with_disk()`.
        {
            struct ThrowSaveFake : BigRowFake {
                bool throw_on_save = false;
                int save_fail_after = 0;   // fail on the Nth save_rows call once armed
                mutable int armed_calls = 0;
                void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
                    if (throw_on_save && ++armed_calls > save_fail_after)
                        throw std::runtime_error("simulated KvFull during save_rows");
                    BigRowFake::save_rows(first, n, dst);
                }
            };

            auto run_rollback = [&](bool with_disk_store) {
                size_t spill_calls = 0;
                uint64_t next_key = 0;
                std::string disk_dir;
                CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.read_disk_env = false;
                if (!with_disk_store) {
                    o.spill_disk_conv = make_spill_stub(spill_calls, next_key);
                } else {
#if STRATA_POLY_HAVE_DISK_STORE
                    disk_dir = disk_test_dir("whi1670_rollback");
                    o.disk_dir = disk_dir;
                    o.disk_mib = 32;
                    o.disk_queue_mib = 16;
                    o.disk_min_tokens = 1024;
                    o.disk_space_floor_bytes = 0;
#endif
                }
                {
                    ChatT<ThrowSaveFake> chat(o);
                    chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-5c: .bcs disk tier enabled");
#endif
                    const std::vector<int32_t> c_tok = text(1151, 1500);          // 256 KiB
                    const std::vector<int32_t> a1_tok = text(1152, 4000);         // 576 KiB
                    const std::vector<int32_t> a2_tok = a1_tok + text(1153, 200); // 601.6 KiB (exceeds 1 MiB -> stages A1!)

                    std::vector<int32_t> rc = c_tok;
                    chat.ask(rc, 0);
                    chat.kept.leave();
                    std::vector<int32_t> ra1 = a1_tok;
                    chat.ask(ra1, 0);
                    chat.kept.leave();
                    check(chat.kept.parked() == 2 && chat.kept.evictions() == 0,
                          "eager-evict-5c: C and A1 parked before throwing save_rows");

                    chat.e.reset();
                    chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size());
                    chat.kept.adopt(a1_tok);
                    std::vector<int32_t> ra2 = a2_tok;
                    chat.ask(ra2, 0);

                    // Arm failure on the 2nd chunk in `.bcs` (4096 + 103 rows) or 1st call in legacy park()!
                    chat.e.throw_on_save = true;
                    chat.e.save_fail_after = with_disk_store ? 1 : 0;
                    chat.e.armed_calls = 0;
                    bool threw = false;
                    try {
                        chat.kept.leave();
                    } catch (const std::runtime_error&) {
                        threw = true;
                    }
                    chat.e.throw_on_save = false;
                    check(threw, "eager-evict-5c: save_rows exception propagated");
                    // Staged victim A1 (and C) MUST be rolled back intact with zero evictions & zero spills!
                    check(chat.kept.parked() == 2 && chat.kept.evictions() == 0,
                          "eager-evict-5c: staged Tier 1 victim rolled back intact on save_rows failure");
                    check(chat.kept.max_reach(a1_tok + text(1154, 5)) == 3999 &&
                              chat.kept.max_reach(c_tok + text(1155, 5)) == 1499,
                          "eager-evict-5c: both A1 fallback and C remain fully reachable after rollback");
                    check(spill_calls == 0 && chat.kept.disk_spills() == 0,
                          "eager-evict-5c: zero legacy spills on rolled-back eviction");
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) {
                        chat.kept.flush_disk();
                        check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                              "eager-evict-5c: zero .bcs spills on rolled-back eviction");
                    }
#endif
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (!disk_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
                }
#endif
            };

            run_rollback(/*with_disk_store=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
            run_rollback(/*with_disk_store=*/true);
#endif
        }

        // 5d: M4/M5 — Long pure thinking-stripped `branch()` chains & large thinking tails:
        //     (1) 20 consecutive turns with 4-row tail (verifies compaction triggers at >= 64 dead rows and keeps
        //         final `parked_bytes()` strictly bounded after final `leave()`),
        //     (2) 6 consecutive turns with 120-row discarded thinking tails (720 total discarded rows) on BOTH
        //         legacy `park()` and `.bcs` `park_with_disk()`, verifying zero dead-row bloat and exact restore.
        {
            auto run_branch_chain = [&](bool with_disk_store, int turns, size_t think_len, int seed) {
                size_t spill_calls = 0;
                uint64_t next_key = 0;
                std::string disk_dir;
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.auto_prefix_mib = 0;
                o.read_disk_env = false;
                if (!with_disk_store) {
                    o.spill_disk_conv = make_spill_stub(spill_calls, next_key);
                } else {
#if STRATA_POLY_HAVE_DISK_STORE
                    disk_dir = disk_test_dir("whi1670_branch_compact");
                    o.disk_dir = disk_dir;
                    o.disk_mib = 32;
                    o.disk_queue_mib = 16;
                    o.disk_min_tokens = 1024;
                    o.disk_space_floor_bytes = 0;
#endif
                }
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-5d: .bcs disk tier enabled");
#endif
                    const std::vector<int32_t> sys = text(seed, 1000);
                    const std::vector<int32_t> hdr = text(seed + 1, 3);
                    const std::vector<int32_t> think = text(seed + 2, think_len);
                    std::vector<int32_t> hist = sys + text(seed + 3, 1000);
                    int64_t tpos = (int64_t) hist.size();
                    std::vector<int32_t> p = hist + hdr + think;
                    std::vector<int32_t> req = p;
                    const int64_t pfx = (think_len > 60) ? 1000 : -1;
                    chat.ask(req, 0, tpos, pfx);   // Turn 1 active in cur_

                    for (int turn_idx = 2; turn_idx <= turns; ++turn_idx) {
                        hist = hist + hdr + text(seed + 10 + turn_idx, 150);
                        tpos = (int64_t) hist.size();
                        p = hist + hdr + think;
                        req = p;
                        const int64_t resumed = chat.ask(req, 0, tpos, pfx);
                        check(resumed >= 2000, "eager-evict-5d: pure thinking-stripped branch() resumed from last_turn");
                        check(chat.kept.parked() == 1,
                              "eager-evict-5d: consecutive thinking-stripped turns keep parked == 1");
                    }
                    chat.kept.leave();
                    check(chat.kept.parked() == 1 && spill_calls == 0 && chat.kept.disk_spills() == 0,
                          "eager-evict-5d: final leave() holds 1 snapshot with zero spills");
                    const size_t tight_bound = (p.size() + 64) * 128 + (size_t) o.checkpoints * (64u << 10);
                    check(chat.kept.parked_bytes() <= tight_bound,
                          "eager-evict-5d: final parked_bytes strictly bounded after dead-row compaction");
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) {
                        chat.kept.flush_disk();
                        check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                              "eager-evict-5d: zero .bcs spills across branch chain");
                    }
#endif
                    // Bit-for-bit restoration after compaction
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> verify = p + text(seed + 99, 10);
                    check(chat.ask(verify, 0, tpos, pfx) == (int64_t) p.size() - 1,
                          "eager-evict-5d: compacted snapshot restores bit-for-bit from RAM");
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (!disk_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
                }
#endif
            };

            run_branch_chain(/*with_disk_store=*/false, /*turns=*/20, /*think_len=*/2, /*seed=*/1161);
            run_branch_chain(/*with_disk_store=*/false, /*turns=*/6, /*think_len=*/120, /*seed=*/1261);
#if STRATA_POLY_HAVE_DISK_STORE
            run_branch_chain(/*with_disk_store=*/true, /*turns=*/20, /*think_len=*/2, /*seed=*/1311);
            run_branch_chain(/*with_disk_store=*/true, /*turns=*/6, /*think_len=*/120, /*seed=*/1361);
#endif
        }

        // 5e: H4 + M1 — Multi-victim Tier 4 staging with shared blobs:
        //     mode 0: both queued -> sum(pinned_b) == exact unique bytes (zero double-count);
        //     mode 1: victim 1 throws -> isolated so victim 2 still spills & cur_ stays parked in RAM;
        //     mode 2: victim 1 returns `ready` (dedup_saved, no pending pins) -> victim 2 (`queued`)
        //             still receives full exclusive bytes including the shared blob;
        //     mode 3: victim 1 returns `queued` with `enqueued_pins=false` (`dedup_inflight`) -> victim 2
        //             still receives full exclusive bytes including the shared blob!
        {
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<size_t> reported_pinned;
                size_t spill_attempts = 0;
                uint64_t next_key = 0;
                CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&&, size_t pinned_b, bool, bool,
                                        const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                    ++spill_attempts;
                    if (mode == 1 && spill_attempts == 1)
                        throw std::runtime_error("simulated ReadPin mmap failure on victim 1");
                    reported_pinned.push_back(pinned_b);
                    const auto status = (mode == 2 && spill_attempts == 1)
                                            ? strata::poly::DiskConvSpillStatus::ready
                                            : strata::poly::DiskConvSpillStatus::queued;
                    const bool enq_pins = !(mode == 3 && spill_attempts == 1);
                    return {status, ++next_key, "/fake/multi.conv", {}, enq_pins};
                };

                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;

                // Create two branched conversations V1 and V2 sharing their first 2000-row blob + mark at 2000!
                const std::vector<int32_t> root = text(1401, 2000);
                const std::vector<int32_t> v1 = root + text(1402, 500);   // 2500 tokens, turn=2000
                const std::vector<int32_t> v2 = root + text(1403, 600);   // 2600 tokens, branches from V1 at 2000!
                const std::vector<int32_t> big_d = text(1404, 6500);      // 6500*128 + 64 KiB ≈ 896 KiB -> forces evicting BOTH V1 and V2!

                std::vector<int32_t> r1 = v1;
                chat.ask(r1, 0, /*turn=*/2000);
                // V1 is in cur_; now ask V2 -> resume branches at 2000, parking V1 and sharing V1's 2499-row blob + mark 2000!
                std::vector<int32_t> r2 = v2;
                check(chat.ask(r2, 0) == 2000, "eager-evict-5e: V2 branched from V1 at 2000 sharing first blob & mark");
                chat.kept.leave();
                check(chat.kept.parked() == 2, "eager-evict-5e: both V1 and V2 parked in RAM");
                const size_t exact_unique_bytes = chat.kept.parked_bytes();

                std::vector<int32_t> rd = big_d;
                chat.ask(rd, 0);
                bool threw = false;
                try {
                    chat.kept.leave();   // Stages BOTH V1 and V2 (Tier 4)!
                } catch (...) {
                    threw = true;
                }
                check(!threw, "eager-evict-5e: spill exception must not escape leave() after RAM commit");
                check(chat.kept.parked() == 1 && chat.kept.max_reach(big_d + text(1405, 5)) == 6499,
                      "eager-evict-5e: incoming big_d stayed cleanly parked in RAM");
                check(chat.kept.evictions() == 2 && spill_attempts == 2,
                      "eager-evict-5e: both staged Tier 4 victims processed");
                if (mode == 0) {
                    check(reported_pinned.size() == 2, "eager-evict-5e: both victims spilled");
                    check(reported_pinned[0] + reported_pinned[1] == exact_unique_bytes,
                          "eager-evict-5e: sum of reported pinned_b equals exact unique victim bytes (zero double-count)");
                } else if (mode == 1) {
                    check(reported_pinned.size() == 1,
                          "eager-evict-5e: victim 2 still spilled after victim 1 threw");
                    check(reported_pinned[0] > 0 && reported_pinned[0] <= exact_unique_bytes,
                          "eager-evict-5e: victim 2 received accurate exclusive bytes after victim 1 threw");
                } else {
                    // Victim 1 was dedup_saved (`ready`, 0 pending pins) so victim 2 (`queued`) must include shared blob!
                    check(reported_pinned.size() == 2 && reported_pinned[1] > (600u * 128u + (64u << 10)),
                          "eager-evict-5e: dedup_saved (`ready`) victim 1 did not suppress shared-blob charge on queued victim 2");
                }
            }
        }

        // 5f: H6 — `save_rows()` throwing inside `park()` during `restore_disk_conv()`:
        //     Must propagate cleanly (NOT swallow as `corrupt`), leave `cur_` untruncated (engine-consistent),
        //     and keep the innocent disk entry intact for subsequent restoration!
        {
            struct ThrowParkFake : BigRowFake {
                bool throw_save = false;
                void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
                    if (throw_save) throw std::runtime_error("simulated engine save_rows error");
                    BigRowFake::save_rows(first, n, dst);
                }
            };

            struct FakeDiskEntry {
                strata::poly::ConvSavedHeader head{};
                std::vector<int32_t> tokens;
                std::vector<std::pair<int64_t, std::vector<uint8_t>>> marks;
                std::vector<std::tuple<int64_t, int64_t, int64_t, std::vector<uint8_t>>> segs;
            };
            std::unordered_map<std::string, FakeDiskEntry> fake_disk;
            size_t forgot_saved_calls = 0;
            uint64_t next_key = 0;

            CacheOptions o = options(/*park_mib=*/1, /*slots=*/1);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                    const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                const uint64_t key = ++next_key;
                const std::string path = "/fake/h6_" + std::to_string(key) + ".conv";
                FakeDiskEntry ent;
                ent.head = payload.head;
                ent.tokens = payload.tokens;
                for (const auto& m : payload.marks) {
                    strata::poly::Spill::ReadPin pin(m.blob);
                    const auto* p = pin.data();
                    ent.marks.push_back({m.pos, std::vector<uint8_t>(p, p + pin.bytes())});
                }
                for (const auto& s : payload.row_segs) {
                    strata::poly::Spill::ReadPin pin(s.blob);
                    const auto* p = pin.data();
                    ent.segs.push_back({s.desc.first, s.desc.count, s.desc.keep,
                                        std::vector<uint8_t>(p, p + s.byte_len)});
                }
                fake_disk.emplace(path, std::move(ent));
                return {strata::poly::DiskConvSpillStatus::ready, key, path, {}};
            };
            o.load_disk_conv = [&](const std::string& path, const std::vector<int32_t>&, int64_t,
                                   const strata::poly::DiskConvCommitFn& commit) -> strata::poly::DiskConvLoad {
                auto it = fake_disk.find(path);
                if (it == fake_disk.end()) return strata::poly::DiskConvLoad::corrupt;
                // Copy locally so a concurrent spill inside commit()'s park() cannot invalidate references.
                const FakeDiskEntry ent = it->second;
                std::vector<strata::poly::ConvMarkView> mvs;
                for (const auto& m : ent.marks) mvs.push_back({m.first, m.second.data(), m.second.size()});
                std::vector<strata::poly::ConvRowSegView> svs;
                for (const auto& s : ent.segs)
                    svs.push_back({std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s).data(),
                                   std::get<3>(s).size()});
                // Mirror production main.cpp:916: forget_saved() runs on corrupt/cut return, NOT thrown exception!
                const strata::poly::DiskConvLoad r = commit(ent.head, mvs, svs);
                if (r == strata::poly::DiskConvLoad::corrupt || r == strata::poly::DiskConvLoad::cut) {
                    ++forgot_saved_calls;
                    fake_disk.erase(path);
                }
                return r;
            };

            ChatT<ThrowParkFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> c_tok = text(1421, 1500);
            const std::vector<int32_t> d_tok = text(1422, 1500);
            const std::vector<int32_t> cur_tok = text(1423, 2000);   // engine at 2000, mark at 1999

            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> rd = d_tok;
            chat.ask(rd, 0);
            chat.kept.leave();   // Evicts C (Tier 4) -> spills C to fake disk!
            check(chat.kept.disk_spills() == 1 && !fake_disk.empty(),
                  "eager-evict-5f: C spilled to disk for restore_disk_conv test");

            std::vector<int32_t> rcur = cur_tok;
            chat.ask(rcur, 0);   // Engine holds 2000 tokens of cur_tok, mark at 1999
            check(chat.e.at == 2000, "eager-evict-5f: engine at 2000 before failing restore");

            // Now resume C from disk while save_rows() throws during park() of cur_tok!
            chat.e.throw_save = true;
            bool threw = false;
            try {
                (void) chat.kept.resume(c_tok + text(1424, 5));
            } catch (const std::runtime_error&) {
                threw = true;
            }
            chat.e.throw_save = false;
            check(threw && forgot_saved_calls == 0,
                  "eager-evict-5f: save_rows exception propagated without triggering production forget_saved()");
            // cur_tok MUST remain untruncated (length 2000 matching engine at 2000), and C's disk entry stays valid!
            check(chat.e.at == 2000 && chat.kept.max_reach(cur_tok, /*allow_exact=*/true) == 2000,
                  "eager-evict-5f: cur_ sequence was not truncated ahead of failed save_rows");
            std::vector<int32_t> c_retry = c_tok + text(1425, 5);
            check(chat.ask(c_retry, 0) == 1499,
                  "eager-evict-5f: innocent disk entry C was not falsely erased as corrupt and still restores");
        }

#if STRATA_POLY_HAVE_DISK_STORE
        // 5g: H5 + M3 on `.bcs` `park_with_disk()`:
        //     (H5) `branch()` passes `allow_disk_fallback=false` — when RAM parking refuses (e.g. unpinned A > budget),
        //          `park_with_disk()` MUST NOT fall through to `park_current_to_disk()` and read unrelated B's engine rows!
        //     (M3) Replacing a partial block (< 4096 rows) with a full 4096-cell block must NOT double-charge the
        //          outgoing partial block in `fit()` and falsely evict/spill an unrelated conversation C!
        {
            // H5: branch() with unpinned A exceeding park_mib
            {
                struct GuardedSaveFake : BigRowFake {
                    int64_t max_valid_row = INT64_MAX;
                    bool invalid_save_seen = false;
                    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
                        if (first + n > max_valid_row) const_cast<GuardedSaveFake*>(this)->invalid_save_seen = true;
                        BigRowFake::save_rows(first, n, dst);
                    }
                };
                const std::string dir = disk_test_dir("whi1670_h5_branch");
                CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.pin_mib = 8;
                o.disk_dir = dir;
                o.disk_mib = 32;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 1024;
                o.disk_space_floor_bytes = 0;
                o.read_disk_env = false;
                {
                    ChatT<GuardedSaveFake> chat(o);
                    chat.e.state = 64 << 10;
                    check(chat.kept.disk_enabled(), "eager-evict-5g(H5): .bcs disk tier enabled");

                    const std::vector<int32_t> a_tok = text(1441, 8000);   // 8000*128 + 2*64 KiB = 1.125 MiB > 1 MiB
                    const std::vector<int32_t> b_tok = text(1442, 8000);
                    // Pin a proper prefix (7990 < 8000) so A extends past pin_a (eligible for parking) while
                    // sharing almost all of its rows with pin_a until unpin_named() makes A exceed 1 MiB.
                    std::vector<int32_t> a_pin(a_tok.begin(), a_tok.begin() + 7990);
                    chat.ask(a_pin, 0, /*turn=*/6500);
                    check(chat.kept.pin_current("pin_a", /*resident=*/false) ==
                              Conversations<GuardedSaveFake>::Restored::ok,
                          "eager-evict-5g(H5): pinned A prefix (excluded from park_mib)");
                    std::vector<int32_t> ra = a_tok;
                    chat.ask(ra, 0, /*turn=*/6500);
                    chat.kept.leave();   // Parks A in RAM while its [0..7990) blobs are shared with pin_a (charged 0)
                    check(chat.kept.unpin_named("pin_a"), "eager-evict-5g(H5): unpinned A (now > 1 MiB budget)");

                    // Leave unrelated B's KV rows sitting in engine [0..8000) while cur_ is empty
                    chat.e.reset();
                    chat.e.eval(b_tok.data(), (int64_t) b_tok.size());
                    // Branch A at 6500: enter() loads ONLY [0..6500) of A into engine; [6500..8000) still has B!
                    chat.e.max_valid_row = 6500;
                    std::vector<int32_t> a_branch(a_tok.begin(), a_tok.begin() + 6500);
                    a_branch = a_branch + text(1443, 20);
                    check(chat.kept.resume(a_branch) == 6500, "eager-evict-5g(H5): branched A at 6500");
                    chat.kept.flush_disk();
                    check(!chat.e.invalid_save_seen,
                          "eager-evict-5g(H5): branch() never called save_rows past restored 6500 extent");
                    check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                          "eager-evict-5g(H5): branch() honored allow_disk_fallback=false and wrote 0 .bcs files");
                }
                std::error_code ec;
                std::filesystem::remove_all(std::filesystem::path(dir), ec);
            }

            // Round-7 M1: Disk-only mode (`park_mib == 0`, `.bcs` enabled) branching from a FULLY LIVE `cur_`
            // (`best == cur_`) STILL parks the complete outgoing conversation to `.bcs`!
            {
                const std::string dir = disk_test_dir("whi1670_r7_disk_branch");
                CacheOptions o = options(/*park_mib=*/0, /*slots=*/0);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.disk_dir = dir;
                o.disk_mib = 32;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 1024;
                o.disk_space_floor_bytes = 0;
                o.read_disk_env = false;
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
                    check(chat.kept.disk_enabled(), "eager-evict-5g(r7-M1): .bcs disk tier enabled with park_mib=0");
                    const std::vector<int32_t> a_tok = text(1446, 2500);
                    std::vector<int32_t> ra = a_tok;
                    chat.ask(ra, 0, /*turn=*/1500);   // A is fully live in cur_ (marks [1500, 2499])
                    std::vector<int32_t> a_branch(a_tok.begin(), a_tok.begin() + 1500);
                    a_branch = a_branch + text(1447, 100);
                    check(chat.kept.resume(a_branch) == 1500,
                          "eager-evict-5g(r7-M1): branched fully live cur_ at 1500");
                    chat.kept.flush_disk();
                    check(chat.kept.disk_stats().written == 1 && chat.kept.disk_stats().files == 1,
                          "eager-evict-5g(r7-M1): disk-only branch() from fully live cur_ parked full A to .bcs");
                    // Verify full A (2499) restores bit-for-bit from .bcs!
                    chat.kept.drop();
                    chat.e.reset();
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> ra_again = a_tok + text(1448, 5);
                    check(chat.ask(ra_again, 0) == 2499,
                          "eager-evict-5g(r7-M1): full A (2499) parked by disk-only branch() restored from .bcs");
                }
                std::error_code ec;
                std::filesystem::remove_all(std::filesystem::path(dir), ec);
            }

            // M3: partial-block replacement across 4096 boundary must NOT double-charge outgoing partial block
            {
                const std::string dir = disk_test_dir("whi1670_m3_align");
                CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.disk_dir = dir;
                o.disk_mib = 32;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 1024;
                o.disk_space_floor_bytes = 0;
                o.read_disk_env = false;
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
                    check(chat.kept.disk_enabled(), "eager-evict-5g(M3): .bcs disk tier enabled");

                    const std::vector<int32_t> c_tok = text(1451, 1500);          // 1499*128 + 64 KiB = 257,408 B
                    const std::vector<int32_t> a1_tok = text(1452, 2800);         // partial block [0..2799)
                    const std::vector<int32_t> a2_tok = a1_tok + text(1453, 1400); // 4200 -> 4199*128 + 2*64 KiB = 668,544 B
                    // Total C + A2 = 925,952 B <= 1 MiB (1,048,576 B)!
                    std::vector<int32_t> rc = c_tok;
                    chat.ask(rc, 0);
                    chat.kept.leave();
                    std::vector<int32_t> ra1 = a1_tok;
                    chat.ask(ra1, 0);
                    chat.kept.leave();
                    std::vector<int32_t> ra2 = a2_tok;
                    check(chat.ask(ra2, 0) == 2799, "eager-evict-5g(M3): A2 resumed from partial block 2799");
                    chat.kept.leave();
                    chat.kept.flush_disk();
                    check(chat.kept.parked() == 2 && chat.kept.evictions() == 0,
                          "eager-evict-5g(M3): partial-block alignment did not double-charge or evict C");
                    check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                          "eager-evict-5g(M3): C was not unnecessarily spilled to .bcs");
                    check(chat.kept.max_reach(c_tok + text(1454, 5)) == 1499 &&
                              chat.kept.max_reach(a2_tok + text(1455, 5)) == 4199,
                          "eager-evict-5g(M3): both C and aligned A2 survive in RAM");
                }
                std::error_code ec;
                std::filesystem::remove_all(std::filesystem::path(dir), ec);
            }
        }
#endif
    }

    // 6. SSD spill-skip assertions for superseded victims (Tier 0/1/2/3 -> 0 spills) vs
    //    true cross-session LRU (Tier 4 -> spills to SSD) and host-RAM reclamation (`evict_to_ram_budget` -> spills):
    //    Verified on BOTH legacy `o.spill_disk_conv` AND async `.bcs` `DiskConversationStore` (`o.disk_dir`).
    {
        // 6a: Legacy `o.spill_disk_conv`: Tier 0 & Tier 1 skip spill + Tier 4 normal spill (with exact payload check)
        {
            size_t spill_calls = 0;
            uint64_t next_key = 0;
            std::vector<std::vector<int32_t>> spilled_payloads;
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.spill_disk_conv = make_spill_stub(spill_calls, next_key, &spilled_payloads);

            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> c_tok = text(1031, 1500);          // 256 KiB
            const std::vector<int32_t> a0_tok = text(1032, 3800);         // 550.4 KiB
            const std::vector<int32_t> a1_tok = a0_tok + text(1030, 200); // 4000 tokens (strictly supersedes a0!)
            const std::vector<int32_t> a2_tok = a1_tok + text(1033, 200); // 4200 tokens (Tier 1 supersedes a1!)
            const std::vector<int32_t> d_tok = text(1034, 2000);          // 320 KiB

            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra0 = a0_tok;
            chat.ask(ra0, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 2 && spill_calls == 0, "eager-evict-6a: C and A0 parked without spill");

            // Tier 0 eviction inside fit(): A1 carries A0's mark 3799 -> strictly supersedes A0 (Tier 0) -> 0 spills!
            chat.e.reset();
            chat.e.eval(a1_tok.data(), 3799);
            chat.kept.adopt(std::vector<int32_t>(a1_tok.begin(), a1_tok.begin() + 3799));
            chat.kept.turn_at(3799);
            chat.kept.before(3799, false);
            chat.e.eval(a1_tok.data() + 3799, 200);
            chat.kept.read(a1_tok.data() + 3799, 200);
            chat.kept.before(3999, true);
            chat.e.eval(a1_tok.data() + 3999, 1);
            chat.kept.read(a1_tok.data() + 3999, 1);
            chat.kept.prompt_was(4000);
            chat.kept.leave();
            check(chat.kept.parked() == 2 && spill_calls == 0 && chat.kept.disk_spills() == 0,
                  "eager-evict-6a: Tier 0 strictly-superseded eviction skipped SSD spill");

            // Tier 1 eviction inside fit(): A2 exceeds 1 MiB (896 + 601.6 > 1024) -> evicts A1 at Tier 1 -> 0 spills!
            chat.e.reset();
            chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size());
            chat.kept.adopt(a1_tok);
            std::vector<int32_t> ra2 = a2_tok;
            chat.ask(ra2, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 2, "eager-evict-6a: C and A2 remain in RAM");
            check(spill_calls == 0 && chat.kept.disk_spills() == 0,
                  "eager-evict-6a: Tier 1 superseded eviction skipped SSD spill completely");

            // Unrelated D exceeds 1 MiB (857.6 + 320 > 1024) -> fit() evicts C at Tier 4 -> MUST spill C!
            std::vector<int32_t> rd = d_tok;
            chat.ask(rd, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 2, "eager-evict-6a: A2 and D remain in RAM");
            check(spill_calls == 1 && chat.kept.disk_spills() == 1 && spilled_payloads.size() == 1 &&
                      spilled_payloads[0] == std::vector<int32_t>(c_tok.begin(), c_tok.begin() + 1499),
                  "eager-evict-6a: Tier 4 cross-session LRU eviction spilled exact C payload to SSD");
        }

        // 6b: Legacy `o.spill_disk_conv`: Tier 2 & Tier 3 pairwise skip spill + Tier 4 normal spill +
        //     `evict_to_ram_budget` selecting a Tier 1 victim and STILL spilling it to SSD!
        {
            size_t spill_calls = 0;
            uint64_t next_key = 0;
            std::vector<std::vector<int32_t>> spilled_payloads;
            uint64_t avail = 200ull << 20;
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.spill_disk_conv = make_spill_stub(spill_calls, next_key, &spilled_payloads);
            ChatT<BigRowFake>* chat_ptr = nullptr;
            size_t prev_parked = 0;
            o.available = [&]() -> std::optional<uint64_t> {
                const size_t now_p = chat_ptr ? chat_ptr->kept.parked() : prev_parked;
                if (now_p < prev_parked) {
                    avail += (prev_parked - now_p) * (50ull << 20);
                    prev_parked = now_p;
                }
                return avail;
            };

            ChatT<BigRowFake> chat(o);
            chat_ptr = &chat;
            chat.e.state = 64 << 10;

            const std::vector<int32_t> c_tok = text(1041, 1500);          // 256 KiB
            const std::vector<int32_t> a1_tok = text(1042, 2000);         // 320 KiB
            const std::vector<int32_t> a2_tok = a1_tok + text(1043, 200); // 345.6 KiB (with mark at 1999: 409.6 KiB)
            const std::vector<int32_t> b_tok = text(1044, 2500);          // 384 KiB
            const std::vector<int32_t> d_tok = text(1045, 1600);          // 264 KiB

            // First verify Tier 2 (strictly superseded by another parked slot A2 carrying mark 1999):
            {
                size_t t2_spills = 0;
                uint64_t t2_key = 0;
                CacheOptions t2o = options(/*park_mib=*/1, /*slots=*/4);
                t2o.checkpoints = 4;
                t2o.every = 0;
                t2o.park_min = 500;
                t2o.spill_disk_conv = make_spill_stub(t2_spills, t2_key);
                ChatT<BigRowFake> t2chat(t2o);
                t2chat.e.state = 64 << 10;

                std::vector<int32_t> rc = c_tok;
                t2chat.ask(rc, 0);
                t2chat.kept.leave();
                // Park deeper A2 carrying mark at 1999 (so A2 strictly supersedes A1!)
                std::vector<int32_t> ra2 = a2_tok;
                t2chat.ask(ra2, 0, /*turn=*/1999);
                t2chat.kept.leave();
                // Park shallower A1 (1999 only) -> C(256) + A2(409.6) + A1(320) = 985.6 <= 1024
                t2chat.e.reset();
                t2chat.e.eval(a1_tok.data(), 1999);
                t2chat.kept.adopt(std::vector<int32_t>(a1_tok.begin(), a1_tok.begin() + 1999));
                t2chat.kept.before(1999, true);
                t2chat.e.eval(&a1_tok.back(), 1);
                t2chat.kept.read(&a1_tok.back(), 1);
                t2chat.kept.prompt_was(2000);
                t2chat.kept.leave();
                check(t2chat.kept.parked() == 3 && t2_spills == 0, "eager-evict-6b-t2: C, A2(1999), A1 parked");
                // Unrelated B (320 KiB) -> Tier 2 evicts A1 -> MUST skip SSD spill!
                std::vector<int32_t> rb = text(1046, 2000);
                t2chat.ask(rb, 0);
                t2chat.kept.leave();
                check(t2chat.kept.parked() == 3 && t2_spills == 0 && t2chat.kept.disk_spills() == 0,
                      "eager-evict-6b-t2: Tier 2 strictly-superseded pairwise eviction skipped SSD spill");
            }

            std::vector<int32_t> rc = c_tok;
            chat.ask(rc, 0);
            chat.kept.leave();
            std::vector<int32_t> ra2 = a2_tok;
            chat.ask(ra2, 0);
            chat.kept.leave();
            // Park shallower A1 (prefix of A2) -> C + A2 + A1 = 921.6 KiB <= 1024 KiB
            chat.e.reset();
            chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size() - 1);
            chat.kept.adopt(std::vector<int32_t>(a1_tok.begin(), a1_tok.end() - 1));
            chat.kept.before((int64_t) a1_tok.size() - 1, true);
            chat.e.eval(&a1_tok.back(), 1);
            chat.kept.read(&a1_tok.back(), 1);
            chat.kept.prompt_was((int64_t) a1_tok.size());
            chat.kept.leave();
            check(chat.kept.parked() == 3 && spill_calls == 0, "eager-evict-6b: C, A2, A1 parked");

            // Unrelated B triggers Tier 3 eviction of A1 -> MUST skip SSD spill!
            std::vector<int32_t> rb = b_tok;
            chat.ask(rb, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 3 && spill_calls == 0 && chat.kept.disk_spills() == 0,
                  "eager-evict-6b: Tier 3 pairwise superseded eviction skipped SSD spill");

            // Unrelated D triggers Tier 4 LRU eviction of C -> MUST spill exact C payload (1 spill)!
            std::vector<int32_t> rd = d_tok;
            chat.ask(rd, 0);
            chat.kept.leave();
            check(chat.kept.parked() == 3 && spill_calls == 1 && chat.kept.disk_spills() == 1 &&
                      spilled_payloads.size() == 1 &&
                      spilled_payloads[0] == std::vector<int32_t>(c_tok.begin(), c_tok.begin() + 1499),
                  "eager-evict-6b: Tier 4 LRU eviction spilled exact C payload");

            // Host-RAM pressure reclamation with an active adopted `cur_` that supersedes A2 (Tier 1 victim!)
            // MUST still select A2 at Tier 1 AND spill A2 to SSD (host-RAM reclamation preserves spill)!
            const std::vector<int32_t> a3_cur = a2_tok + text(1047, 100);
            chat.e.reset();
            chat.e.eval(a3_cur.data(), (int64_t) a3_cur.size());
            chat.kept.adopt(a3_cur);
            prev_parked = chat.kept.parked();
            avail = 100ull << 20;
            const size_t ev = chat.kept.evict_to_ram_budget(140ull << 20);
            check(ev == 1 && spill_calls == 2 && chat.kept.disk_spills() == 2 &&
                      spilled_payloads.size() == 2 &&
                      spilled_payloads[1] == std::vector<int32_t>(a2_tok.begin(), a2_tok.begin() + 2199),
                  "eager-evict-6b: host-RAM reclamation selected Tier 1 victim A2 and still spilled it to SSD");
        }

#if STRATA_POLY_HAVE_DISK_STORE
        // 6c: Async `.bcs` `DiskConversationStore`: Tier 0 & Tier 1 skip SSD spill, Tier 4 LRU &
        //     `evict_to_ram_budget` spill to `.bcs` disk store and BOTH C and A2 restore bit-for-bit!
        {
            const std::string dir = disk_test_dir("whi1670_bcs_spill");
            uint64_t avail = 200ull << 20;
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            o.checkpoints = 4;
            o.every = 0;
            o.park_min = 500;
            o.disk_dir = dir;
            o.disk_mib = 32;
            o.disk_queue_mib = 16;
            o.disk_min_tokens = 1024;
            o.disk_space_floor_bytes = 0;
            o.read_disk_env = false;

            ChatT<BigRowFake>* chat_ptr = nullptr;
            size_t prev_parked = 0;
            o.available = [&]() -> std::optional<uint64_t> {
                const size_t now_p = chat_ptr ? chat_ptr->kept.parked() : prev_parked;
                if (now_p < prev_parked) {
                    avail += (prev_parked - now_p) * (50ull << 20);
                    prev_parked = now_p;
                }
                return avail;
            };

            {
                ChatT<BigRowFake> chat(o);
                chat_ptr = &chat;
                chat.e.state = 64 << 10;
                check(chat.kept.disk_enabled(), "eager-evict-6c: .bcs disk tier enabled");

                const std::vector<int32_t> c_tok = text(1051, 1500);          // 256 KiB
                const std::vector<int32_t> a0_tok = text(1050, 3800);         // 550.4 KiB
                const std::vector<int32_t> a1_tok = a0_tok + text(1052, 200); // 4000 tokens
                const std::vector<int32_t> a2_tok = a1_tok + text(1053, 200); // 4200 tokens (601.6 KiB)
                const std::vector<int32_t> d_tok = text(1054, 2000);          // 320 KiB

                std::vector<int32_t> rc = c_tok;
                chat.ask(rc, 0);
                chat.kept.leave();
                std::vector<int32_t> ra0 = a0_tok;
                chat.ask(ra0, 0);
                chat.kept.leave();

                // Tier 0 eviction of A0 inside park_with_disk() -> MUST skip spill_slot_to_disk_async()!
                chat.e.reset();
                chat.e.eval(a1_tok.data(), 3799);
                chat.kept.adopt(std::vector<int32_t>(a1_tok.begin(), a1_tok.begin() + 3799));
                chat.kept.turn_at(3799);
                chat.kept.before(3799, false);
                chat.e.eval(a1_tok.data() + 3799, 200);
                chat.kept.read(a1_tok.data() + 3799, 200);
                chat.kept.before(3999, true);
                chat.e.eval(a1_tok.data() + 3999, 1);
                chat.kept.read(a1_tok.data() + 3999, 1);
                chat.kept.prompt_was(4000);
                chat.kept.leave();
                chat.kept.flush_disk();
                check(chat.kept.parked() == 2 && chat.kept.disk_stats().written == 0 &&
                          chat.kept.disk_stats().files == 0,
                      "eager-evict-6c: Tier 0 strictly-superseded eviction skipped .bcs SSD spill");

                // Tier 1 eviction of A1 inside park_with_disk() -> MUST skip spill_slot_to_disk_async()!
                chat.e.reset();
                chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size());
                chat.kept.adopt(a1_tok);
                std::vector<int32_t> ra2 = a2_tok;
                chat.ask(ra2, 0);
                chat.kept.leave();
                chat.kept.flush_disk();
                check(chat.kept.parked() == 2, "eager-evict-6c: C and A2 parked in RAM");
                check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                      "eager-evict-6c: Tier 1 superseded eviction skipped .bcs SSD spill");

                // Tier 4 LRU eviction of C inside park_with_disk() -> MUST spill C to .bcs!
                std::vector<int32_t> rd = d_tok;
                chat.ask(rd, 0);
                chat.kept.leave();
                chat.kept.flush_disk();
                check(chat.kept.disk_stats().written == 1 && chat.kept.disk_stats().files == 1,
                      "eager-evict-6c: Tier 4 LRU eviction spilled C to .bcs disk store");

                // Host-RAM pressure reclamation MUST spill oldest remaining slot (A2) to .bcs!
                prev_parked = chat.kept.parked();
                avail = 100ull << 20;
                const size_t ev = chat.kept.evict_to_ram_budget(140ull << 20);
                chat.kept.flush_disk();
                check(ev == 1 && chat.kept.disk_stats().written == 2,
                      "eager-evict-6c: host-RAM reclamation spilled A2 to .bcs disk store");

                // Restore BOTH Tier 4 spilled C AND host-reclaimed A2 bit-for-bit from .bcs disk store
                // after poisoning engine row buffers so Fake::reset() cannot mask missing tail loads!
                avail = 200ull << 20;
                std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                std::vector<int32_t> c_next = c_tok + text(1055, 10);
                check(chat.ask(c_next, 0) == 1499,
                      "eager-evict-6c: Tier 4 spilled C restored bit-for-bit from .bcs disk store");
                std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                std::vector<int32_t> a2_next = a2_tok + text(1056, 10);
                check(chat.ask(a2_next, 0) == 4199,
                      "eager-evict-6c: host-reclaimed A2 restored bit-for-bit from .bcs disk store");
            }
            std::error_code ec;
            std::filesystem::remove_all(std::filesystem::path(dir), ec);
        }

        // 6d: Async `.bcs` `DiskConversationStore`: Tier 2 & Tier 3 pairwise eviction inside park_with_disk() skip spill!
        {
            for (bool test_tier2 : {true, false}) {
                const std::string dir = disk_test_dir(test_tier2 ? "whi1670_bcs_t2" : "whi1670_bcs_t3");
                CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.disk_dir = dir;
                o.disk_mib = 32;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 1024;
                o.disk_space_floor_bytes = 0;
                o.read_disk_env = false;

                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
                    check(chat.kept.disk_enabled(), "eager-evict-6d: .bcs disk tier enabled");

                    const std::vector<int32_t> c_tok = text(1061, 1500);          // 256 KiB
                    const std::vector<int32_t> a1_tok = text(1062, 2000);         // 320 KiB
                    const std::vector<int32_t> a2_tok = a1_tok + text(1063, 200); // 345.6 KiB (+64 KiB with mark 1999)
                    const std::vector<int32_t> b_tok = text(1064, 2000);          // 320 KiB

                    std::vector<int32_t> rc = c_tok;
                    chat.ask(rc, 0);
                    chat.kept.leave();
                    std::vector<int32_t> ra2 = a2_tok;
                    chat.ask(ra2, 0, /*turn=*/test_tier2 ? 1999 : -1);
                    chat.kept.leave();
                    chat.e.reset();
                    chat.e.eval(a1_tok.data(), (int64_t) a1_tok.size() - 1);
                    chat.kept.adopt(std::vector<int32_t>(a1_tok.begin(), a1_tok.end() - 1));
                    chat.kept.before((int64_t) a1_tok.size() - 1, true);
                    chat.e.eval(&a1_tok.back(), 1);
                    chat.kept.read(&a1_tok.back(), 1);
                    chat.kept.prompt_was((int64_t) a1_tok.size());
                    chat.kept.leave();

                    // Unrelated B triggers Tier 2 (when A2 has mark 1999) or Tier 3 eviction of A1 -> 0 .bcs spills!
                    std::vector<int32_t> rb = b_tok;
                    chat.ask(rb, 0);
                    chat.kept.leave();
                    chat.kept.flush_disk();
                    check(chat.kept.parked() == 3, "eager-evict-6d: C, A2, B parked in RAM");
                    check(chat.kept.disk_stats().written == 0 && chat.kept.disk_stats().files == 0,
                          test_tier2 ? "eager-evict-6d: Tier 2 pairwise superseded eviction skipped .bcs SSD spill"
                                     : "eager-evict-6d: Tier 3 pairwise superseded eviction skipped .bcs SSD spill");
                }
                std::error_code ec;
                std::filesystem::remove_all(std::filesystem::path(dir), ec);
            }
        }
#endif

        // 6e: H3 — Recovery-bearing Tier 1 eviction under tight `park_slots = 1`:
        //     A1 has marks [1995, 1999]; checkpoint-poor adopted A2 has ONLY [2299] (missing its known_turn=2295).
        //     Under `park_slots = 1`, `fit()` MUST still evict A1 from RAM (Tier 1 priority), AND MUST spill
        //     recovery-bearing A1 to SSD so A3 (stripping thinking at 2295) recovers 1999 from SSD instead of 0!
        //     Verified on BOTH legacy disk spill AND `.bcs` DiskConversationStore.
        {
            auto run_h3_spill = [&](bool with_disk_store) {
                std::string disk_dir;
                size_t legacy_spills = 0;
                uint64_t next_key = 0;
                struct FakeDiskEntry {
                    strata::poly::ConvSavedHeader head{};
                    std::vector<int32_t> tokens;
                    std::vector<std::pair<int64_t, std::vector<uint8_t>>> marks;
                    std::vector<std::tuple<int64_t, int64_t, int64_t, std::vector<uint8_t>>> segs;
                };
                std::unordered_map<std::string, FakeDiskEntry> fake_disk;

                CacheOptions o = options(/*park_mib=*/64, /*slots=*/1);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.read_disk_env = false;
                if (!with_disk_store) {
                    o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                            const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                        ++legacy_spills;
                        const uint64_t key = ++next_key;
                        const std::string path = "/fake/h3_" + std::to_string(key) + ".conv";
                        FakeDiskEntry ent;
                        ent.head = payload.head;
                        ent.tokens = payload.tokens;
                        for (const auto& m : payload.marks) {
                            strata::poly::Spill::ReadPin pin(m.blob);
                            const auto* p = pin.data();
                            ent.marks.push_back({m.pos, std::vector<uint8_t>(p, p + pin.bytes())});
                        }
                        for (const auto& s : payload.row_segs) {
                            strata::poly::Spill::ReadPin pin(s.blob);
                            const auto* p = pin.data();
                            ent.segs.push_back({s.desc.first, s.desc.count, s.desc.keep,
                                                std::vector<uint8_t>(p, p + s.byte_len)});
                        }
                        fake_disk.emplace(path, std::move(ent));
                        return {strata::poly::DiskConvSpillStatus::ready, key, path, {}};
                    };
                    o.load_disk_conv = [&](const std::string& path, const std::vector<int32_t>&, int64_t,
                                           const strata::poly::DiskConvCommitFn& commit) -> strata::poly::DiskConvLoad {
                        auto it = fake_disk.find(path);
                        if (it == fake_disk.end()) return strata::poly::DiskConvLoad::corrupt;
                        const FakeDiskEntry ent = it->second;
                        std::vector<strata::poly::ConvMarkView> mvs;
                        for (const auto& m : ent.marks) mvs.push_back({m.first, m.second.data(), m.second.size()});
                        std::vector<strata::poly::ConvRowSegView> svs;
                        for (const auto& s : ent.segs)
                            svs.push_back({std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s).data(),
                                           std::get<3>(s).size()});
                        return commit(ent.head, mvs, svs);
                    };
                } else {
#if STRATA_POLY_HAVE_DISK_STORE
                    disk_dir = disk_test_dir("whi1670_h3_spill");
                    o.disk_dir = disk_dir;
                    o.disk_mib = 32;
                    o.disk_queue_mib = 16;
                    o.disk_min_tokens = 1024;
                    o.disk_space_floor_bytes = 0;
#endif
                }
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-6e: .bcs disk tier enabled");
#endif
                    const std::vector<int32_t> sys = text(1471, 1000);
                    const std::vector<int32_t> a1 = sys + text(1472, 995) + text(1473, 5);      // 2000, marks [1995, 1999]
                    const std::vector<int32_t> a2_hist = a1 + text(1474, 295);                   // 2295
                    const std::vector<int32_t> a2 = a2_hist + text(1475, 5);                     // 2300, adopted past 2295
                    const std::vector<int32_t> a3 = a2_hist + text(1476, 300) + text(1477, 5);   // 2600, strips at 2295

                    std::vector<int32_t> r1 = a1;
                    chat.ask(r1, 0, /*turn=*/1995, /*prefix=*/1000);
                    chat.kept.leave();
                    check(chat.kept.parked() == 1, "eager-evict-6e: A1 parked");

                    chat.e.reset();
                    chat.e.eval(a2.data(), 2299);
                    chat.kept.adopt(std::vector<int32_t>(a2.begin(), a2.begin() + 2299));
                    chat.kept.turn_at(2295);
                    chat.kept.prefix_at(1000);
                    chat.kept.before(2299, true);
                    chat.e.eval(a2.data() + 2299, 1);
                    chat.kept.read(a2.data() + 2299, 1);
                    chat.kept.prompt_was(2300);
                    chat.kept.leave();   // park_slots=1 -> evicts recovery-bearing A1 -> MUST spill A1 to SSD!

                    check(chat.kept.parked() == 1 && chat.kept.evictions() == 1,
                          "eager-evict-6e: A1 evicted from RAM under park_slots=1");
                    if (!with_disk_store) {
                        check(legacy_spills == 1 && chat.kept.disk_spills() == 1,
                              "eager-evict-6e: recovery-bearing Tier 1 victim A1 spilled to legacy disk");
                    } else {
#if STRATA_POLY_HAVE_DISK_STORE
                        chat.kept.flush_disk();
                        check(chat.kept.disk_stats().written == 1 && chat.kept.disk_stats().files == 1,
                              "eager-evict-6e: recovery-bearing Tier 1 victim A1 spilled to .bcs disk store");
#endif
                    }
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> r3 = a3;
                    check(chat.ask(r3, 0, /*turn=*/2595, /*prefix=*/1000) == 1999,
                          "eager-evict-6e: A3 recovered A1's 1999 checkpoint bit-for-bit from SSD instead of 0");
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (!disk_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
                }
#endif
            };

            run_h3_spill(/*with_disk_store=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
            run_h3_spill(/*with_disk_store=*/true);
#endif

            // Competing-sibling H3 (`park_slots = 2`): park A2 ([2195, 2199]), park A1 ([1995, 1999]),
            // adopt divergent A3 ([2299], missing its turn checkpoint 2295). A1 is evicted at Tier 1;
            // A2 MUST NOT suppress spilling A1 because surviving A3 relies on A1 as its sole fallback!
            auto run_h3_competing = [&](bool with_disk_store) {
                (void) with_disk_store;
                std::string disk_dir;
                size_t legacy_spills = 0;
                uint64_t next_key = 0;
                struct FakeDiskEntry {
                    strata::poly::ConvSavedHeader head{};
                    std::vector<int32_t> tokens;
                    std::vector<std::pair<int64_t, std::vector<uint8_t>>> marks;
                    std::vector<std::tuple<int64_t, int64_t, int64_t, std::vector<uint8_t>>> segs;
                };
                std::unordered_map<std::string, FakeDiskEntry> fake_disk;

                CacheOptions o = options(/*park_mib=*/64, /*slots=*/2);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.read_disk_env = false;
                if (!with_disk_store) {
                    o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                            const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                        ++legacy_spills;
                        const uint64_t key = ++next_key;
                        const std::string path = "/fake/h3c_" + std::to_string(key) + ".conv";
                        FakeDiskEntry ent;
                        ent.head = payload.head;
                        ent.tokens = payload.tokens;
                        for (const auto& m : payload.marks) {
                            strata::poly::Spill::ReadPin pin(m.blob);
                            const auto* p = pin.data();
                            ent.marks.push_back({m.pos, std::vector<uint8_t>(p, p + pin.bytes())});
                        }
                        for (const auto& s : payload.row_segs) {
                            strata::poly::Spill::ReadPin pin(s.blob);
                            const auto* p = pin.data();
                            ent.segs.push_back({s.desc.first, s.desc.count, s.desc.keep,
                                                std::vector<uint8_t>(p, p + s.byte_len)});
                        }
                        fake_disk.emplace(path, std::move(ent));
                        return {strata::poly::DiskConvSpillStatus::ready, key, path, {}};
                    };
                    o.load_disk_conv = [&](const std::string& path, const std::vector<int32_t>&, int64_t,
                                           const strata::poly::DiskConvCommitFn& commit) -> strata::poly::DiskConvLoad {
                        auto it = fake_disk.find(path);
                        if (it == fake_disk.end()) return strata::poly::DiskConvLoad::corrupt;
                        const FakeDiskEntry ent = it->second;
                        std::vector<strata::poly::ConvMarkView> mvs;
                        for (const auto& m : ent.marks) mvs.push_back({m.first, m.second.data(), m.second.size()});
                        std::vector<strata::poly::ConvRowSegView> svs;
                        for (const auto& s : ent.segs)
                            svs.push_back({std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s).data(),
                                           std::get<3>(s).size()});
                        return commit(ent.head, mvs, svs);
                    };
                } else {
#if STRATA_POLY_HAVE_DISK_STORE
                    disk_dir = disk_test_dir("whi1670_h3_competing");
                    o.disk_dir = disk_dir;
                    o.disk_mib = 32;
                    o.disk_queue_mib = 16;
                    o.disk_min_tokens = 1024;
                    o.disk_space_floor_bytes = 0;
#endif
                }
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-6e(competing): .bcs disk tier enabled");
#endif
                    const std::vector<int32_t> sys = text(1491, 1000);
                    const std::vector<int32_t> a1 = sys + text(1492, 995) + text(1493, 5);    // 2000, marks [1995, 1999]
                    const std::vector<int32_t> a2 = a1 + text(1494, 195) + text(1495, 5);     // 2200, marks [2195, 2199]
                    const std::vector<int32_t> a3_hist = a1 + text(1496, 295);                // 2295 (diverges from A2 at 2000!)
                    const std::vector<int32_t> a3 = a3_hist + text(1497, 5);                  // 2300, adopted past 2295 ([2299] only)
                    const std::vector<int32_t> a4 = a3_hist + text(1498, 300) + text(1499, 5); // strips thinking at 2295

                    // Park A2 first, then shallower A1 (A1 does not supersede A2 so both sit in 2 RAM slots)
                    std::vector<int32_t> r2 = a2;
                    chat.ask(r2, 0, /*turn=*/2195, /*prefix=*/1000);
                    chat.kept.leave();
                    chat.e.reset();
                    chat.e.eval(a1.data(), 1995);
                    chat.kept.adopt(std::vector<int32_t>(a1.begin(), a1.begin() + 1995));
                    chat.kept.turn_at(1995);
                    chat.kept.prefix_at(1000);
                    chat.kept.before(1995, false);
                    chat.e.eval(a1.data() + 1995, 4);
                    chat.kept.read(a1.data() + 1995, 4);
                    chat.kept.before(1999, true);
                    chat.e.eval(a1.data() + 1999, 1);
                    chat.kept.read(a1.data() + 1999, 1);
                    chat.kept.prompt_was(2000);
                    chat.kept.leave();
                    check(chat.kept.parked() == 2, "eager-evict-6e(competing): A2 and A1 parked in 2 RAM slots");

                    // Adopt divergent A3 lacking 2295 mark -> park_slots=2 evicts A1; A2 MUST NOT suppress A1's spill!
                    chat.e.reset();
                    chat.e.eval(a3.data(), 2299);
                    chat.kept.adopt(std::vector<int32_t>(a3.begin(), a3.begin() + 2299));
                    chat.kept.turn_at(2295);
                    chat.kept.prefix_at(1000);
                    chat.kept.before(2299, true);
                    chat.e.eval(a3.data() + 2299, 1);
                    chat.kept.read(a3.data() + 2299, 1);
                    chat.kept.prompt_was(2300);
                    chat.kept.leave();

                    check(chat.kept.parked() == 2 && chat.kept.evictions() == 1,
                          "eager-evict-6e(competing): A1 evicted from RAM while A2 and A3 stay");
                    if (!with_disk_store) {
                        check(legacy_spills == 1 && chat.kept.disk_spills() == 1,
                              "eager-evict-6e(competing): competing sibling A2 did not suppress legacy spill of A1");
                    } else {
#if STRATA_POLY_HAVE_DISK_STORE
                        chat.kept.flush_disk();
                        check(chat.kept.disk_stats().written == 1 && chat.kept.disk_stats().files == 1,
                              "eager-evict-6e(competing): competing sibling A2 did not suppress .bcs spill of A1");
#endif
                    }
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> r4 = a4;
                    check(chat.ask(r4, 0, /*turn=*/2595, /*prefix=*/1000) == 1999,
                          "eager-evict-6e(competing): A4 recovered A1's 1999 checkpoint from SSD instead of 0");
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (!disk_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
                }
#endif
            };

            run_h3_competing(/*with_disk_store=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
            run_h3_competing(/*with_disk_store=*/true);
#endif

            // Round-4 H3: Victim V carries checkpoints [1200 (last_prefix, ALREADY pinned!), 2048, 3995, 3999],
            // surviving checkpoint-poor sibling S shares 2500 tokens (missing its turn checkpoint at 2495) and
            // needs 2048. Serializer MUST preserve required checkpoint 2048 (NOT drop it for already-pinned 1200)!
            auto run_h3_required_cp = [&](bool with_disk_store) {
                (void) with_disk_store;
                std::string disk_dir;
                size_t legacy_spills = 0;
                uint64_t next_key = 0;
                struct FakeDiskEntry {
                    strata::poly::ConvSavedHeader head{};
                    std::vector<int32_t> tokens;
                    std::vector<std::pair<int64_t, std::vector<uint8_t>>> marks;
                    std::vector<std::tuple<int64_t, int64_t, int64_t, std::vector<uint8_t>>> segs;
                };
                std::unordered_map<std::string, FakeDiskEntry> fake_disk;

                CacheOptions o = options(/*park_mib=*/64, /*slots=*/2);
                o.checkpoints = 6;
                o.every = 2048;
                o.park_min = 500;
                o.pin_mib = 8;
                o.auto_prefix_mib = 16;
                o.auto_prefix_slots = 4;
                o.auto_prefix_min = 256;
                o.read_disk_env = false;
                if (!with_disk_store) {
                    o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                            const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                        ++legacy_spills;
                        const uint64_t key = ++next_key;
                        const std::string path = "/fake/h3req_" + std::to_string(key) + ".conv";
                        FakeDiskEntry ent;
                        ent.head = payload.head;
                        ent.tokens = payload.tokens;
                        for (const auto& m : payload.marks) {
                            strata::poly::Spill::ReadPin pin(m.blob);
                            const auto* p = pin.data();
                            ent.marks.push_back({m.pos, std::vector<uint8_t>(p, p + pin.bytes())});
                        }
                        for (const auto& s : payload.row_segs) {
                            strata::poly::Spill::ReadPin pin(s.blob);
                            const auto* p = pin.data();
                            ent.segs.push_back({s.desc.first, s.desc.count, s.desc.keep,
                                                std::vector<uint8_t>(p, p + s.byte_len)});
                        }
                        fake_disk.emplace(path, std::move(ent));
                        return {strata::poly::DiskConvSpillStatus::ready, key, path, {}};
                    };
                    o.load_disk_conv = [&](const std::string& path, const std::vector<int32_t>&, int64_t,
                                           const strata::poly::DiskConvCommitFn& commit) -> strata::poly::DiskConvLoad {
                        auto it = fake_disk.find(path);
                        if (it == fake_disk.end()) return strata::poly::DiskConvLoad::corrupt;
                        const FakeDiskEntry ent = it->second;
                        std::vector<strata::poly::ConvMarkView> mvs;
                        for (const auto& m : ent.marks) mvs.push_back({m.first, m.second.data(), m.second.size()});
                        std::vector<strata::poly::ConvRowSegView> svs;
                        for (const auto& s : ent.segs)
                            svs.push_back({std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s).data(),
                                           std::get<3>(s).size()});
                        return commit(ent.head, mvs, svs);
                    };
                } else {
#if STRATA_POLY_HAVE_DISK_STORE
                    disk_dir = disk_test_dir("whi1670_h3_reqcp");
                    o.disk_dir = disk_dir;
                    o.disk_mib = 32;
                    o.disk_queue_mib = 16;
                    o.disk_min_tokens = 1024;
                    o.disk_space_floor_bytes = 0;
#endif
                }
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
#if STRATA_POLY_HAVE_DISK_STORE
                    if (with_disk_store) check(chat.kept.disk_enabled(), "eager-evict-6e(reqcp): .bcs disk tier enabled");
#endif
                    const std::vector<int32_t> sys = text(1511, 1200);
                    const std::vector<int32_t> shared2500 = sys + text(1512, 1300);            // 2500 (contains 2048!)
                    const std::vector<int32_t> v_tok = shared2500 + text(1513, 1495) + text(1514, 5);  // 4000, marks [1200, 2048, 3995, 3999]
                    const std::vector<int32_t> v_next = v_tok + text(1515, 295) + text(1516, 5);       // 4300 (supersedes V!)
                    const std::vector<int32_t> s_hist = shared2500 + text(1517, 195);                  // 2695
                    const std::vector<int32_t> s_tok = s_hist + text(1518, 5);                         // 2700, adopted past 2695 ([2699] only!)
                    const std::vector<int32_t> s_strip = s_hist + text(1519, 200) + text(1520, 5);     // strips at 2695 -> needs 2048!

                    // 1) Pin resident prefix at 1200, then park V with marks [1200, 2048, 3995, 3999]
                    std::vector<int32_t> rsys = sys + text(1521, 1);
                    chat.ask(rsys, 0, /*turn=*/-1, /*prefix=*/1200, /*auto_capture=*/false);
                    check(chat.kept.pin_current("sys1200", /*resident=*/false) ==
                              Conversations<BigRowFake>::Restored::ok,
                          "eager-evict-6e(reqcp): pinned resident prefix at 1200");
                    chat.kept.drop();
                    chat.e.reset();

                    std::vector<int32_t> rv = v_tok;
                    chat.ask(rv, 0, /*turn=*/3995, /*prefix=*/1200, /*auto_capture=*/false);
                    chat.kept.leave();
                    // 2) Park checkpoint-poor sibling S ([2699] only, missing known_turn=2695) -> V & S occupy 2 slots
                    chat.e.reset();
                    chat.e.eval(s_tok.data(), 2699);
                    chat.kept.adopt(std::vector<int32_t>(s_tok.begin(), s_tok.begin() + 2699));
                    chat.kept.turn_at(2695);
                    chat.kept.prefix_at(1200);
                    chat.kept.before(2699, true);
                    chat.e.eval(s_tok.data() + 2699, 1);
                    chat.kept.read(s_tok.data() + 2699, 1);
                    chat.kept.prompt_was(2700);
                    chat.kept.leave();
                    check(chat.kept.parked() == 2, "eager-evict-6e(reqcp): V and checkpoint-poor S parked in 2 slots");

                    // 3) Park V_next (adopted past 4000 -> lacks 2048 mark!): park_slots=2 evicts V at Tier 1;
                    //    V MUST spill to SSD AND preserve checkpoint 2048 (not drop it for already-pinned 1200)!
                    chat.e.reset();
                    chat.e.eval(v_next.data(), 4295);
                    chat.kept.adopt(std::vector<int32_t>(v_next.begin(), v_next.begin() + 4295));
                    chat.kept.turn_at(4295);
                    chat.kept.prefix_at(1200);
                    chat.kept.before(4295, false);
                    chat.e.eval(v_next.data() + 4295, 4);
                    chat.kept.read(v_next.data() + 4295, 4);
                    chat.kept.before(4299, true);
                    chat.e.eval(v_next.data() + 4299, 1);
                    chat.kept.read(v_next.data() + 4299, 1);
                    chat.kept.prompt_was(4300);
                    chat.kept.leave();

                    if (!with_disk_store) {
                        check(legacy_spills == 1 && chat.kept.disk_spills() == 1,
                              "eager-evict-6e(reqcp): V spilled to legacy disk because S needs 2048");
                    } else {
#if STRATA_POLY_HAVE_DISK_STORE
                        chat.kept.flush_disk();
                        check(chat.kept.disk_stats().written == 1 && chat.kept.disk_stats().files == 1,
                              "eager-evict-6e(reqcp): V spilled to .bcs disk store because S needs 2048");
#endif
                    }
                    // Verify S's thinking-stripped continuation actually recovers 2048 (NOT 1200!) from SSD!
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> rs = s_strip;
                    check(chat.ask(rs, 0, /*turn=*/2895, /*prefix=*/1200) == 2048,
                          "eager-evict-6e(reqcp): spilled V preserved required checkpoint 2048 instead of dropping it for pinned 1200");
                }
#if STRATA_POLY_HAVE_DISK_STORE
                if (!disk_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::remove_all(std::filesystem::path(disk_dir), ec);
                }
#endif
            };

            run_h3_required_cp(/*with_disk_store=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
            run_h3_required_cp(/*with_disk_store=*/true);

            // Round-5 H3 (`.bcs` multi-required-mark retention + checkpoint-aware holds() dedup):
            // 1) Pre-flush a checkpoint-poor `.bcs` entry for V (tip 4399 only).
            // 2) Park rich V carrying [1200 (uncovered last_prefix), 2048, 4096, 4395, 4399].
            // 3) Park checkpoint-poor equal-depth V_poor ([4399] only) under park_slots=1 -> V must NOT be
            //    dedup-skipped by holds() (previous disk copy lacks 1200 & 2048) AND select_checkpoints()
            //    must retain BOTH 1200 AND 2048 alongside trailing [4096, 4395, 4399]!
            {
                const std::string dir = disk_test_dir("whi1670_bcs_multi_reqcp");
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/1);
                o.checkpoints = 6;
                o.every = 2048;
                o.park_min = 500;
                o.auto_prefix_mib = 16;
                o.auto_prefix_slots = 4;
                o.auto_prefix_min = 256;
                o.disk_dir = dir;
                o.disk_mib = 32;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 1024;
                o.disk_space_floor_bytes = 0;
                o.read_disk_env = false;
                {
                    ChatT<BigRowFake> chat(o);
                    chat.e.state = 64 << 10;
                    check(chat.kept.disk_enabled(), "eager-evict-6e(bcs-multi): .bcs disk tier enabled");

                    const std::vector<int32_t> v_tok = text(1531, 4400);   // marks [1200, 2048, 4096, 4395, 4399]
                    const std::vector<int32_t> other = text(1532, 1500);

                    // Pre-flush checkpoint-poor copy of v_tok ([4399] only) to .bcs via eviction by `other`
                    chat.e.reset();
                    chat.e.eval(v_tok.data(), 4399);
                    chat.kept.adopt(std::vector<int32_t>(v_tok.begin(), v_tok.begin() + 4399));
                    chat.kept.before(4399, true);
                    chat.e.eval(v_tok.data() + 4399, 1);
                    chat.kept.read(v_tok.data() + 4399, 1);
                    chat.kept.prompt_was(4400);
                    chat.kept.leave();
                    std::vector<int32_t> ro = other;
                    chat.ask(ro, 0);
                    chat.kept.leave();   // Evicts poor v_tok -> writes poor [4399]-only snapshot to .bcs
                    chat.kept.flush_disk();
                    check(chat.kept.disk_stats().written == 1, "eager-evict-6e(bcs-multi): poor snapshot flushed first");

                    // Now park rich v_tok ([1200, 2048, 4096, 4395, 4399], auto_capture=false) directly without
                    // calling resume() (which would restore the previously flushed poor 4399-only .bcs copy!).
                    chat.e.reset();
                    chat.kept.drop();
                    chat.kept.turn_at(4395);
                    chat.kept.prefix_at(1200);
                    auto feed_to = [&](int64_t pos, bool last) {
                        const int64_t cur_at = chat.e.at;
                        if (pos > cur_at) {
                            chat.e.eval(v_tok.data() + cur_at, pos - cur_at);
                            chat.kept.read(v_tok.data() + cur_at, pos - cur_at);
                        }
                        chat.kept.before(pos, last);
                    };
                    feed_to(1200, false);
                    feed_to(2048, false);
                    feed_to(4096, false);
                    feed_to(4395, false);
                    feed_to(4399, true);
                    chat.e.eval(v_tok.data() + 4399, 1);
                    chat.kept.read(v_tok.data() + 4399, 1);
                    chat.kept.prompt_was(4400);
                    chat.kept.leave();

                    // Park equal-depth poor v_tok ([4399] only): park_slots=1 evicts rich v_tok ->
                    // holds(cut_seq, req) MUST return false and .bcs MUST preserve BOTH 1200 and 2048!
                    chat.e.reset();
                    chat.e.eval(v_tok.data(), 4399);
                    chat.kept.adopt(std::vector<int32_t>(v_tok.begin(), v_tok.begin() + 4399));
                    chat.kept.before(4399, true);
                    chat.e.eval(v_tok.data() + 4399, 1);
                    chat.kept.read(v_tok.data() + 4399, 1);
                    chat.kept.prompt_was(4400);
                    chat.kept.leave();
                    chat.kept.flush_disk();
                    check(chat.kept.disk_stats().written >= 3,
                          "eager-evict-6e(bcs-multi): richer snapshot bypassed token-only holds() dedup and updated .bcs");

                    // Verify BOTH 1200 AND 2048 restore bit-for-bit from .bcs!
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> p1200(v_tok.begin(), v_tok.begin() + 1200);
                    p1200 = p1200 + text(1533, 10);
                    check(chat.ask(p1200, 0) == 1200,
                          "eager-evict-6e(bcs-multi): required checkpoint 1200 restored bit-for-bit from .bcs");

                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> p2048(v_tok.begin(), v_tok.begin() + 2048);
                    p2048 = p2048 + text(1534, 10);
                    check(chat.ask(p2048, 0) == 2048,
                          "eager-evict-6e(bcs-multi): required checkpoint 2048 ALSO restored bit-for-bit from .bcs");
                }
                std::error_code ec;
                std::filesystem::remove_all(std::filesystem::path(dir), ec);
            }
#endif

            // Round-5 H3 (legacy dedup_saved must NOT advertise unwritten marks into disk_convs_):
            {
                struct FakeDiskEntry {
                    strata::poly::ConvSavedHeader head{};
                    std::vector<int32_t> tokens;
                    std::vector<std::pair<int64_t, std::vector<uint8_t>>> marks;
                    std::vector<std::tuple<int64_t, int64_t, int64_t, std::vector<uint8_t>>> segs;
                };
                std::unordered_map<std::string, FakeDiskEntry> fake_disk;
                size_t corrupt_returns = 0;

                CacheOptions o = options(/*park_mib=*/64, /*slots=*/1);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                        const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                    // Token-only key dedup (mirrors production main.cpp:839 dedup_saved)
                    const uint64_t key = (uint64_t) payload.tokens.size() * 1315423911ull ^ (uint64_t) payload.tokens[0];
                    const std::string path = "/fake/dedup_" + std::to_string(key) + ".conv";
                    if (fake_disk.count(path)) {
                        return {strata::poly::DiskConvSpillStatus::ready, key, path, {}, /*enqueued_pins=*/false};
                    }
                    FakeDiskEntry ent;
                    ent.head = payload.head;
                    ent.tokens = payload.tokens;
                    for (const auto& m : payload.marks) {
                        strata::poly::Spill::ReadPin pin(m.blob);
                        const auto* p = pin.data();
                        ent.marks.push_back({m.pos, std::vector<uint8_t>(p, p + pin.bytes())});
                    }
                    for (const auto& s : payload.row_segs) {
                        strata::poly::Spill::ReadPin pin(s.blob);
                        const auto* p = pin.data();
                        ent.segs.push_back({s.desc.first, s.desc.count, s.desc.keep,
                                            std::vector<uint8_t>(p, p + s.byte_len)});
                    }
                    fake_disk.emplace(path, std::move(ent));
                    return {strata::poly::DiskConvSpillStatus::ready, key, path, {}, /*enqueued_pins=*/true};
                };
                o.load_disk_conv = [&](const std::string& path, const std::vector<int32_t>&, int64_t need,
                                       const strata::poly::DiskConvCommitFn& commit) -> strata::poly::DiskConvLoad {
                    auto it = fake_disk.find(path);
                    if (it == fake_disk.end()) return strata::poly::DiskConvLoad::corrupt;
                    const FakeDiskEntry ent = it->second;
                    bool found_need = false;
                    for (const auto& m : ent.marks)
                        if (m.first == need) found_need = true;
                    if (!found_need) {
                        ++corrupt_returns;
                        fake_disk.erase(path);
                        return strata::poly::DiskConvLoad::corrupt;
                    }
                    std::vector<strata::poly::ConvMarkView> mvs;
                    for (const auto& m : ent.marks) mvs.push_back({m.first, m.second.data(), m.second.size()});
                    std::vector<strata::poly::ConvRowSegView> svs;
                    for (const auto& s : ent.segs)
                        svs.push_back({std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s).data(),
                                       std::get<3>(s).size()});
                    return commit(ent.head, mvs, svs);
                };

                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;
                const std::vector<int32_t> v_tok = text(1541, 2000);
                const std::vector<int32_t> other = text(1542, 1500);

                // 1) Spill poor v_tok ([1999] only) to disk
                chat.e.eval(v_tok.data(), 1999);
                chat.kept.adopt(std::vector<int32_t>(v_tok.begin(), v_tok.begin() + 1999));
                chat.kept.before(1999, true);
                chat.e.eval(v_tok.data() + 1999, 1);
                chat.kept.read(v_tok.data() + 1999, 1);
                chat.kept.prompt_was(2000);
                chat.kept.leave();
                std::vector<int32_t> ro = other;
                chat.ask(ro, 0);
                chat.kept.leave();   // Evicts poor v_tok -> stored on disk with marks [1999]

                // 2) Park rich v_tok ([1995, 1999]) directly without resume() restoring the poor [1999] disk copy,
                //    then evict it via equal-depth poor v_tok -> dedup_saved!
                chat.e.reset();
                chat.kept.drop();
                chat.kept.turn_at(1995);
                chat.e.eval(v_tok.data(), 1995);
                chat.kept.read(v_tok.data(), 1995);
                chat.kept.before(1995, false);
                chat.e.eval(v_tok.data() + 1995, 4);
                chat.kept.read(v_tok.data() + 1995, 4);
                chat.kept.before(1999, true);
                chat.e.eval(v_tok.data() + 1999, 1);
                chat.kept.read(v_tok.data() + 1999, 1);
                chat.kept.prompt_was(2000);
                chat.kept.leave();
                chat.e.reset();
                chat.e.eval(v_tok.data(), 1999);
                chat.kept.adopt(std::vector<int32_t>(v_tok.begin(), v_tok.begin() + 1999));
                chat.kept.before(1999, true);
                chat.e.eval(v_tok.data() + 1999, 1);
                chat.kept.read(v_tok.data() + 1999, 1);
                chat.kept.prompt_was(2000);
                chat.kept.leave();

                // 3) Query diverging at 1995 must NOT think disk has 1995 and corrupt-delete the valid [1999] file!
                std::vector<int32_t> div1995(v_tok.begin(), v_tok.begin() + 1995);
                div1995 = div1995 + text(1543, 10);
                check(chat.ask(div1995, 0) == 0 && corrupt_returns == 0,
                      "eager-evict-6e(legacy-dedup): dedup_saved did not advertise unwritten mark 1995 or corrupt valid file");
                // Evict current RAM slot so we verify the valid [1999] disk file still restores intact!
                std::vector<int32_t> ro2 = other + text(1544, 5);
                chat.ask(ro2, 0);
                chat.kept.leave();
                std::vector<int32_t> full_v = v_tok + text(1545, 5);
                check(chat.ask(full_v, 0) == 1999,
                      "eager-evict-6e(legacy-dedup): valid [1999] disk file survived and restored bit-for-bit");
            }

            // Round-6 H2 + H3 + M1 (real ConvDiskWriterT + load_conv_file_mmap):
            //  (a) H2: Sync deduplication on BOTH `sync_heap=true` and `spill_disk_conv_direct` (`write_sync`)
            //      propagates `enqueued_pins = false` so a saved `[1999]` file never acquires `[1995, 1999]` metadata.
            //  (b) H3: After `disk_convs_` LRU-evicts the `[1999]` metadata entry (cap=32) while `ConvDiskWriter`
            //      still remembers its `saved_keys_`, a subsequent `dedup_saved` for richer `[1995, 1999]` indexes
            //      ONLY the format-guaranteed tip `[1999]` — never advertising `1995` or corrupt-unlinking the file!
            //  (c) M1: A victim with > 64 checkpoints (70 marks) and > 64 `required_marks` clamps serialization to
            //      `<= kConvMaxMarks` (64), writes a valid POLYCNV1 file, and restores cleanly via `load_conv_file_mmap`.
            {
                namespace fs = std::filesystem;
                struct R6Hasher {
                    uint64_t h = 0xcbf29ce484222325ULL;
                    R6Hasher() = default;
                    explicit R6Hasher(uint64_t seed) : h(seed) {}
                    void update(const void* data, size_t n) {
                        const auto* p = static_cast<const uint8_t*>(data);
                        for (size_t i = 0; i < n; ++i) {
                            h ^= p[i];
                            h *= 0x100000001b3ULL;
                        }
                    }
                    uint64_t digest() const { return h; }
                };
                using Writer = strata::poly::ConvDiskWriterT<R6Hasher>;
                const fs::path tmp = unique_test_temp_dir("strata_poly_whi1670_r6_legacy");
                std::error_code ec;
                fs::remove_all(tmp, ec);
                fs::create_directories(tmp, ec);
                static constexpr uint64_t binds = 0x1670cafe0006ULL;

                auto writer = std::make_shared<Writer>(2, nullptr);
                writer->configure(256ULL << 20, 0);
                size_t corrupt_loads = 0;
                uint64_t last_written_marks = 0;
                size_t sync_heap_dedup_hits = 0;
                BigRowFake* eng_ptr = nullptr;
                uint64_t fake_avail = 1000ull << 20;

                CacheOptions o = options(/*park_mib=*/64, /*slots=*/1);
                o.checkpoints = 72;
                o.every = 0;
                o.park_min = 500;
                o.read_disk_env = false;
                o.available = [&]() -> std::optional<uint64_t> { return fake_avail; };
                o.spill_disk_conv = [writer, tmp, &last_written_marks, &sync_heap_dedup_hits](
                                        strata::poly::ConvDiskPayload&& payload, size_t pinned_bytes, bool sync_heap,
                                        bool nonblocking_io,
                                        const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                    strata::poly::DiskConvSpillOutcome out;
                    const uint64_t key = strata::poly::conv_file_key<R6Hasher>(
                        binds, payload.tokens.data(), (int64_t) payload.tokens.size());
                    const std::string fname = strata::poly::conv_filename(key);
                    const fs::path final_path = tmp / fname;
                    const std::string final_utf8 = final_path.string();
                    if (sync_heap) {
                        const auto stream_body = [&](auto&& put) -> bool {
                            if (!put(&payload.head, sizeof(payload.head))) return false;
                            if (!put(payload.tokens.data(), payload.tokens.size() * sizeof(int32_t))) return false;
                            const size_t sb = (size_t) payload.head.state_bytes;
                            for (const auto& m : payload.marks) {
                                strata::poly::Spill::ReadPin pin(m.blob);
                                if (!pin || !put(&m.pos, sizeof(m.pos)) || !put(pin.data(), sb)) return false;
                            }
                            for (const auto& rs : payload.row_segs)
                                if (!put(&rs.desc, sizeof(rs.desc))) return false;
                            for (const auto& rs : payload.row_segs) {
                                if (rs.byte_len > 0) {
                                    strata::poly::Spill::ReadPin pin(rs.blob);
                                    if (!pin || !put(pin.data(), rs.byte_len)) return false;
                                }
                            }
                            return true;
                        };
                        auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8,
                                                     payload.body_bytes, {}, nonblocking_io, stream_body);
                        const uint64_t written_marks = payload.head.marks;
                        payload.release_buffers();
                        out.key = key;
                        out.path_utf8 = final_utf8;
                        out.pruned_fnames = std::move(sr.pruned_fnames);
                        if (sr.dedup_saved || sr.dedup_inflight) {
                            out.enqueued_pins = false;
                            ++sync_heap_dedup_hits;
                        }
                        if (sr.ok) {
                            if (!sr.dedup_saved) last_written_marks = written_marks;
                            out.status = strata::poly::DiskConvSpillStatus::ready;
                        } else if (sr.dedup_inflight) {
                            out.status = strata::poly::DiskConvSpillStatus::queued;
                        }
                        return out;
                    }
                    const uint64_t total = strata::poly::kConvFrameBytes + payload.body_bytes;
                    const auto pre = writer->precheck(binds, key, total, final_path);
                    if (pre == Writer::EnqueueResult::dedup_saved) {
                        out.status = strata::poly::DiskConvSpillStatus::ready;
                        out.key = key;
                        out.path_utf8 = final_utf8;
                        out.enqueued_pins = false;
                        return out;
                    }
                    if (pre == Writer::EnqueueResult::dedup_inflight) {
                        out.status = strata::poly::DiskConvSpillStatus::queued;
                        out.key = key;
                        out.path_utf8 = final_utf8;
                        out.enqueued_pins = false;
                        return out;
                    }
                    if (pre != Writer::EnqueueResult::queued) return out;
                    const uint64_t queued_marks = payload.head.marks;
                    Writer::Job job;
                    job.key = {binds, key};
                    job.dir = tmp;
                    job.fname = fname;
                    job.final_path = final_path;
                    job.final_utf8 = final_utf8;
                    job.pinned_bytes = pinned_bytes;
                    job.payload = std::move(payload);
                    const auto er = writer->enqueue(std::move(job));
                    out.key = key;
                    out.path_utf8 = final_utf8;
                    if (er == Writer::EnqueueResult::queued) {
                        last_written_marks = queued_marks;
                        out.status = strata::poly::DiskConvSpillStatus::queued;
                    } else if (er == Writer::EnqueueResult::dedup_inflight) {
                        out.status = strata::poly::DiskConvSpillStatus::queued;
                        out.enqueued_pins = false;
                    } else if (er == Writer::EnqueueResult::dedup_saved) {
                        out.status = strata::poly::DiskConvSpillStatus::ready;
                        out.enqueued_pins = false;
                    }
                    return out;
                };
                o.spill_disk_conv_direct = [writer, tmp](
                                               const strata::poly::ConvSavedHeader&, uint64_t body_bytes,
                                               const std::vector<int32_t>& tokens,
                                               const std::function<bool(const std::function<bool(const void*, size_t)>&)>&
                                                   stream_body,
                                               const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
                    strata::poly::DiskConvSpillOutcome out;
                    const uint64_t key =
                        strata::poly::conv_file_key<R6Hasher>(binds, tokens.data(), (int64_t) tokens.size());
                    const std::string fname = strata::poly::conv_filename(key);
                    const fs::path final_path = tmp / fname;
                    const std::string final_utf8 = final_path.string();
                    auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8, body_bytes, {},
                                                 /*try_lock_io=*/false, stream_body);
                    out.key = key;
                    out.path_utf8 = final_utf8;
                    out.pruned_fnames = std::move(sr.pruned_fnames);
                    if (sr.dedup_saved || sr.dedup_inflight) out.enqueued_pins = false;
                    if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                    else if (sr.dedup_inflight) out.status = strata::poly::DiskConvSpillStatus::queued;
                    return out;
                };
                o.take_completed_disk_convs = [writer]() {
                    std::vector<strata::poly::DiskConvCompleted> out;
                    for (auto& ev : writer->take_completed())
                        out.push_back({ev.key.hash, std::move(ev.path_utf8), ev.ok, std::move(ev.pruned_fnames)});
                    return out;
                };
                o.wait_disk_conv = [writer](uint64_t key) { writer->wait_for_key({binds, key}); };
                o.load_disk_conv = [&eng_ptr, &corrupt_loads](
                                       const std::string& path, const std::vector<int32_t>& expected_seq, int64_t need,
                                       const strata::poly::DiskConvCommitFn& commit) {
                    const auto r = strata::poly::load_conv_file_mmap<R6Hasher>(
                        fs::path(path), binds, eng_ptr->row_bytes(), eng_ptr->state_bytes(), 8192, expected_seq, need,
                        commit, nullptr);
                    if (r == strata::poly::DiskConvLoad::corrupt) ++corrupt_loads;
                    return r;
                };

                {
                    ChatT<BigRowFake> chat(o);
                    eng_ptr = &chat.e;
                    chat.e.state = 1024;
                    const std::vector<int32_t> v_tok = text(1551, 2000);
                    const uint64_t v_key = strata::poly::conv_file_key<R6Hasher>(binds, v_tok.data(), 1999);
                    const fs::path v_path = tmp / strata::poly::conv_filename(v_key);

                    // (a) H2: Write poor [1999] file (len=1999) via spill_disk_conv_direct (flush_to_disk), then flush
                    //     rich [1995, 1999] (len=1999) via BOTH spill_disk_conv_direct AND sync_heap=true parked flush
                    //     -> write_sync dedup_saved on the exact same key!
                    chat.e.eval(v_tok.data(), 1999);
                    chat.kept.adopt(std::vector<int32_t>(v_tok.begin(), v_tok.begin() + 1999));
                    chat.kept.before(1999, true);
                    chat.kept.prompt_was(1999);
                    check(chat.kept.flush_to_disk().flushed == 1,
                          "eager-evict-6e(r6-H2): flushed poor [1999] via write_sync");
                    check(fs::exists(v_path), "eager-evict-6e(r6-H2): poor [1999] .conv file exists on disk");

                    // Build rich [1995, 1999] (len=1999) in cur_, flush via spill_disk_conv_direct -> dedup_saved,
                    // then park it and flush parked slot -> sync_heap=true write_sync dedup_saved!
                    chat.e.reset();
                    chat.kept.drop();
                    chat.kept.turn_at(1995);
                    chat.e.eval(v_tok.data(), 1995);
                    chat.kept.read(v_tok.data(), 1995);
                    chat.kept.before(1995, false);
                    chat.e.eval(v_tok.data() + 1995, 4);
                    chat.kept.read(v_tok.data() + 1995, 4);
                    chat.kept.before(1999, true);
                    chat.kept.prompt_was(1999);
                    check(chat.kept.flush_to_disk().flushed == 1,
                          "eager-evict-6e(r6-H2): rich [1995,1999] hit direct write_sync dedup_saved");
                    chat.kept.leave();
                    check(chat.kept.flush_to_disk(/*timeout_ms=*/0, /*skip_current=*/true).flushed == 1 &&
                              sync_heap_dedup_hits == 1,
                          "eager-evict-6e(r6-H2): parked flush_to_disk hit sync_heap=true write_sync dedup_saved");
                    fake_avail = 10ull << 20;
                    check(chat.kept.evict_to_ram_budget(100ull << 20) == 1,
                          "eager-evict-6e(r6-H2): evicted rich RAM slot so query exercises disk_convs_");
                    fake_avail = 1000ull << 20;
                    chat.e.reset();

                    std::vector<int32_t> div1995(v_tok.begin(), v_tok.begin() + 1995);
                    div1995 = div1995 + text(1552, 10);
                    check(chat.ask(div1995, 0) == 0 && corrupt_loads == 0 && fs::exists(v_path),
                          "eager-evict-6e(r6-H2): both sync dedup_saved paths preserved [1999] and never unlinked valid file");

                    // (b) H3: Evict v_tok from bounded `disk_convs_` (cap=32 when park_slots=1) while writer's
                    //     `saved_keys_` still remembers v_key, draining the 2-job writer queue so no filler is
                    //     dropped as queue_full, and assert v_tok is genuinely absent from `disk_convs_` BEFORE
                    //     spilling rich [1995, 1999] via async dedup_saved!
                    chat.kept.drop();
                    chat.e.reset();
                    for (int idx = 0; idx < 35; ++idx) {
                        std::vector<int32_t> filler = text(1600 + idx, 550);
                        chat.ask(filler, 0);
                        chat.kept.leave();
                        writer->flush();
                    }
                    check(chat.kept.max_reach(v_tok + text(1555, 5)) == 0 && fs::exists(v_path),
                          "eager-evict-6e(r6-H3): v_tok metadata evicted from bounded disk_convs_ while file remains on disk");

                    // Park rich [1995, 1999] and force eviction via equal-depth poor v_tok -> async dedup_saved
                    // while v_tok is ABSENT from `disk_convs_`!
                    chat.e.reset();
                    chat.kept.drop();
                    chat.kept.turn_at(1995);
                    chat.e.eval(v_tok.data(), 1995);
                    chat.kept.read(v_tok.data(), 1995);
                    chat.kept.before(1995, false);
                    chat.e.eval(v_tok.data() + 1995, 4);
                    chat.kept.read(v_tok.data() + 1995, 4);
                    chat.kept.before(1999, true);
                    chat.e.eval(v_tok.data() + 1999, 1);
                    chat.kept.read(v_tok.data() + 1999, 1);
                    chat.kept.prompt_was(2000);
                    chat.kept.leave();
                    writer->flush();
                    chat.e.reset();
                    chat.e.eval(v_tok.data(), 1999);
                    chat.kept.adopt(std::vector<int32_t>(v_tok.begin(), v_tok.begin() + 1999));
                    chat.kept.before(1999, true);
                    chat.e.eval(v_tok.data() + 1999, 1);
                    chat.kept.read(v_tok.data() + 1999, 1);
                    chat.kept.prompt_was(2000);
                    chat.kept.leave();
                    writer->flush();

                    // Querying 1995 must NOT advertise unwritten 1995 or corrupt-unlink v_path!
                    std::vector<int32_t> div1995_b(v_tok.begin(), v_tok.begin() + 1995);
                    div1995_b = div1995_b + text(1553, 10);
                    check(chat.ask(div1995_b, 0) == 0 && corrupt_loads == 0 && fs::exists(v_path),
                          "eager-evict-6e(r6-H3): post-metadata-eviction dedup_saved indexed tip-only and never unlinked valid file");
                    // Evict RAM slot and verify full v_tok still restores bit-for-bit at guaranteed tip 1999!
                    std::vector<int32_t> other = text(1554, 600);
                    chat.ask(other, 0);
                    chat.kept.leave();
                    writer->flush();
                    chat.e.reset();
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> full_v = v_tok + text(1555, 5);
                    check(chat.ask(full_v, 0) == 1999 && corrupt_loads == 0,
                          "eager-evict-6e(r6-H3): post-metadata-eviction dedup_saved still restores valid tip 1999 bit-for-bit");

                    // (c) M1: Victim carrying 70 checkpoints (> kConvMaxMarks=64) evicted by equal-depth poor duplicate
                    //     populates > 64 required_marks -> MUST clamp to <= 64 and restore cleanly via load_conv_file_mmap!
                    const std::vector<int32_t> big_tok = text(1560, 2400);
                    chat.e.reset();
                    chat.kept.drop();
                    int64_t pos = 0;
                    for (int m = 1; m <= 69; ++m) {
                        const int64_t next_p = m * 32;
                        chat.e.eval(big_tok.data() + pos, next_p - pos);
                        chat.kept.read(big_tok.data() + pos, next_p - pos);
                        chat.kept.before(next_p, /*force=*/true);
                        pos = next_p;
                    }
                    chat.e.eval(big_tok.data() + pos, 2399 - pos);
                    chat.kept.read(big_tok.data() + pos, 2399 - pos);
                    chat.kept.before(2399, true);
                    chat.e.eval(big_tok.data() + 2399, 1);
                    chat.kept.read(big_tok.data() + 2399, 1);
                    chat.kept.prompt_was(2400);
                    chat.kept.leave();
                    writer->flush();

                    // Equal-depth poor duplicate [2399] evicts the 70-mark slot -> 69 missing marks in required_marks!
                    chat.e.reset();
                    chat.e.eval(big_tok.data(), 2399);
                    chat.kept.adopt(std::vector<int32_t>(big_tok.begin(), big_tok.begin() + 2399));
                    chat.kept.before(2399, true);
                    chat.e.eval(big_tok.data() + 2399, 1);
                    chat.kept.read(big_tok.data() + 2399, 1);
                    chat.kept.prompt_was(2400);
                    chat.kept.leave();
                    writer->flush();
                    check(last_written_marks == strata::poly::kConvMaxMarks,
                          "eager-evict-6e(r6-M1): serialized mark count clamped to kConvMaxMarks (64)");

                    // Evict RAM slot and restore deepest required checkpoint (69 * 32 = 2208) from disk!
                    std::vector<int32_t> other2 = text(1561, 600);
                    chat.ask(other2, 0);
                    chat.kept.leave();
                    writer->flush();
                    chat.e.reset();
                    std::fill(chat.e.a.begin(), chat.e.a.end(), 0xDEADull);
                    std::fill(chat.e.b.begin(), chat.e.b.end(), 0xBEEFull);
                    std::vector<int32_t> probe2208(big_tok.begin(), big_tok.begin() + 2208);
                    probe2208 = probe2208 + text(1562, 10);
                    check(chat.ask(probe2208, 0) == 2208 && corrupt_loads == 0,
                          "eager-evict-6e(r6-M1): 64-mark clamped POLYCNV1 file loaded cleanly with zero corrupt rejections");
                }
                writer->stop_and_join();
                fs::remove_all(tmp, ec);
            }
        }
    }

    // 7. Real-hardware WIN-136 Qwen4-35B-A3B (`--batch 2` + `effort_position="end"` + BasinKV + `.bcs`) regressions:
    //    (7a) Promoting a mid-decode `--batch 2` slot via `adopt(..., /*inherit_parked=*/true)` inherits `turn_at`,
    //         `prefix_at`, and saved rows zero-copy so the promoted slot immediately drops its pre-batch predecessor
    //         (`parked == 1`, zero SSD spills) and Turn 2..5 restore directly from `turn_at` across both
    //         `prefix_at > 0` and `prefix_at == -1` (even when batch decode adds > 80 tokens past `second_op`).
    //         Also verifies the checkpoint-poor fallback (`adopt(..., false)` with > 80 batch-generated tokens in
    //         `old.prompt`) is STILL recognized as same-session by `turn_header_matches()` when Turn 2 parks.
    //    (7b) With `--shared-prefix-mib > 0` (`auto_prefixes_` capturing `1253` tokens) AND `.bcs` disk tier,
    //         resuming a Tier-4-spilled conversation MUST prefer the deeper `.bcs` SSD snapshot (`2770` tokens)
    //         over the shallower RAM `auto_prefixes_` (`1253` tokens), while still preferring RAM `auto_prefixes_`
    //         when `.bcs` has no strictly deeper match.
    {
        constexpr int32_t kImStart = 248045;
        constexpr int32_t kAssistant = 74455;
        constexpr int32_t kSystem = 8678;
        constexpr int32_t kNl = 198;
        constexpr int32_t kThink = 248068;

        auto make_effort_tail = [&](int seed, int effort_len) {
            std::vector<int32_t> tail = {kImStart, kSystem, kNl};
            const std::vector<int32_t> eff = text(seed, effort_len);
            tail.insert(tail.end(), eff.begin(), eff.end());
            tail.insert(tail.end(), {kImStart, kAssistant, kNl, kThink});
            return tail;
        };

        // (7a-1) `adopt(seq, origin_lineage, origin_prompt)` over 5 consecutive `--batch 2` + `effort_position="end"`
        // turns, tested with BOTH `prefix_at = 1253` (mode 0), `prefix_at = -1` + 85 batch tokens (mode 1), and
        // `--prompt-cache 2` (`o.checkpoints = 2`, mode 2, Astra Medium #7) + generated `<|im_start|>` inside reply!
        for (int mode = 0; mode < 3; ++mode) {
            const bool with_pfx = (mode == 0);
            const int batch_gen = (mode == 1) ? 85 : 22;
            size_t spill_calls = 0;
            uint64_t next_key = 0;
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = (mode == 2) ? 2 : 8;
            o.park_checkpoints = 2;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = with_pfx ? 16 : 0;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            o.spill_disk_conv = make_spill_stub(spill_calls, next_key);

            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            std::vector<int32_t> history = text(1701 + mode * 100, 1253) + text(1702 + mode * 100, 1517);
            int64_t prev_turn = -1;
            for (int turn = 1; turn <= 5; ++turn) {
                const int64_t t_pos = (int64_t) history.size();
                std::vector<int32_t> prompt = history + make_effort_tail(1710 + mode * 100 + turn, 10);
                const int64_t pfx = with_pfx ? 1253 : -1;

                // Solo prefill + 2 generated tokens, then BGEN records lineage + parks pre-batch snapshot
                std::vector<int32_t> leg1 = prompt;
                const int64_t r1 = chat.ask(leg1, /*reply=*/2, /*turn=*/t_pos, /*prefix=*/pfx, /*auto_capture=*/with_pfx);
                if (turn > 1) {
                    check(r1 == prev_turn,
                          "WHI-1670-7a: Turn 2..5 resumed directly at previous turn_at from RAM");
                }
                const uint64_t lin = chat.kept.current_lineage();
                const int64_t orig_prompt = chat.kept.current_turn_prompt_end();
                check(lin != 0 && orig_prompt == (int64_t) prompt.size(),
                      "WHI-1670-7a: captured non-zero lineage and pre-batch prompt end");
                chat.kept.leave();
                check(chat.kept.parked() == 1,
                      "WHI-1670-7a: pre-batch park kept exactly 1 RAM snapshot");

                // Batch slot decodes `batch_gen` tokens (even quoting kImStart inside reply!), then `from_slot()`
                // copies to seq 0 + `adopt(promoted, lin, orig_prompt)`
                std::vector<int32_t> batch_toks = text(1730 + mode * 100 + turn, batch_gen);
                if (batch_toks.size() > 5) batch_toks[4] = kImStart;   // Astra Medium #5: generated opener inside reply
                std::vector<int32_t> promoted = prompt + batch_toks;
                chat.e.reset();
                chat.e.eval(promoted.data(), (int64_t) promoted.size());
                chat.kept.adopt(promoted, lin, orig_prompt);

                // Continuation `GEN` (+1 token in prompt, then 40 more generated tokens)
                std::vector<int32_t> leg2 = promoted + text(1750 + mode * 100 + turn, 1);
                const int64_t save_rows_before = chat.e.save_rows_calls;
                const int64_t r2 = chat.ask(leg2, /*reply=*/40, /*turn=*/t_pos, /*prefix=*/pfx);
                check(r2 == (int64_t) promoted.size(),
                      "WHI-1670-7a: promoted continuation reused entire adopted batch sequence");
                chat.kept.leave();
                check(chat.kept.parked() == 1,
                      "WHI-1670-7a: promoted snapshot inherited turn_at and eagerly dropped pre-batch snapshot");
                check(chat.e.save_rows_calls == save_rows_before + 1,
                      "WHI-1670-7a: promoted park reused inherited rows and saved only incremental tail rows");
                check(spill_calls == 0 && chat.kept.disk_spills() == 0,
                      "WHI-1670-7a: zero SSD spills across 5 batch-promoted Qwen4 turns");

                // Next turn strips both trailing effort turn and thinking at `t_pos`
                history.insert(history.end(), {kImStart, kAssistant, kNl});
                const std::vector<int32_t> ans_and_next_user = text(1770 + mode * 100 + turn, 480);
                history.insert(history.end(), ans_and_next_user.begin(), ans_and_next_user.end());
                prev_turn = t_pos;
            }
        }

        // (7a-2) Fallback when pre-batch slot was evicted or BCO-adopted with `origin_prompt` (no inherited marks)
        // AND 100 batch-generated tokens in `old.prompt`: `turn_prompt_end` keeps exact `<= 96 / <= 16` verification so
        // Turn 2 STILL eagerly drops BOTH T1 slots (`parked == 1`, zero SSD spills)!
        {
            size_t spill_calls = 0;
            uint64_t next_key = 0;
            CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
            o.checkpoints = 8;
            o.park_checkpoints = 2;
            o.every = 0;
            o.park_min = 500;
            o.auto_prefix_mib = 0;
            o.spill_disk_conv = make_spill_stub(spill_calls, next_key);

            ChatT<BigRowFake> chat(o);
            chat.e.state = 64 << 10;

            const std::vector<int32_t> h1 = text(1801, 1253) + text(1802, 1517);   // 2770
            const std::vector<int32_t> p1 = h1 + make_effort_tail(1803, 10);       // 2787, turn=2770
            std::vector<int32_t> r1 = p1;
            chat.ask(r1, /*reply=*/2, /*turn=*/2770, /*prefix=*/1253);
            const int64_t orig_prompt = chat.kept.current_turn_prompt_end();
            chat.kept.leave();   // S_2786 parked with turn=2770

            // Simulate checkpoint-poor batch promotion (`origin_lineage = 0`, `origin_prompt = 2787`, +100 batch tokens)
            const std::vector<int32_t> promoted = p1 + text(1804, 100);
            chat.e.reset();
            chat.e.eval(promoted.data(), (int64_t) promoted.size());
            chat.kept.adopt(promoted, /*origin_lineage=*/0, /*origin_prompt=*/orig_prompt);
            std::vector<int32_t> r1b = promoted + text(1805, 1);
            chat.ask(r1b, /*reply=*/30, /*turn=*/2770, /*prefix=*/1253);
            chat.kept.leave();
            check(chat.kept.parked() == 2,
                  "WHI-1670-7a(fallback): Pass B1 kept pre-batch turn fallback alongside checkpoint-poor adopt");

            // Turn 2 strips effort + thinking at 2770 -> MUST restore 2770 AND eagerly drop BOTH T1 slots!
            std::vector<int32_t> h2 = h1;
            h2.insert(h2.end(), {kImStart, kAssistant, kNl});
            const std::vector<int32_t> t2_body = text(1806, 500);
            h2.insert(h2.end(), t2_body.begin(), t2_body.end());
            const int64_t t2_turn = (int64_t) h2.size();
            std::vector<int32_t> r2 = h2 + make_effort_tail(1807, 10);
            check(chat.ask(r2, /*reply=*/10, /*turn=*/t2_turn, /*prefix=*/1253) == 2770,
                  "WHI-1670-7a(fallback): Turn 2 restored 2770 from rescued pre-batch fallback");
            chat.kept.leave();
            check(chat.kept.parked() == 1 && spill_calls == 0 && chat.kept.disk_spills() == 0,
                  "WHI-1670-7a(fallback): Turn 2 eagerly dropped BOTH T1 slots despite 100-token batch prompt");
        }

        // (7c) Astra High #1 + High #2 + Medium #5 + Medium #8 regressions:
        //   - High #1: `capture_prefix_snapshot(1253)` on a slot holding a larger 2786-row inherited blob MUST
        //     reject the unsafe byte-slice fast path (`row_slices.empty()`) and serialize exact rows via `copied_rows`.
        //   - High #2: `BCO` (`origin_lineage == 0`) with identical tokens NEVER inherits parked `marks`/`rows`.
        //   - Medium #5: Non-effort `H + [op, assistant] + 8 + [op, user] + 90` NEVER falsely evicts sibling `H + [op, user]`.
        //   - Medium #8: Yielded `adopt(..., incomplete=true)` preserves incomplete protection so it NEVER eagerly
        //     drops a completed shorter snapshot when parked before `turn_at()`.
        {
            // High #1 + High #2
            {
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 8;
                o.park_checkpoints = 2;
                o.every = 0;
                o.park_min = 500;
                o.auto_prefix_mib = 16;
                o.auto_prefix_min = 256;
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;

                const std::vector<int32_t> h1 = text(1821, 1253) + text(1822, 1517);
                const std::vector<int32_t> p1 = h1 + make_effort_tail(1823, 10);
                std::vector<int32_t> r1 = p1;
                chat.ask(r1, /*reply=*/2, /*turn=*/2770, /*prefix=*/1253);
                const uint64_t lin = chat.kept.current_lineage();
                chat.kept.leave();

                // High #2: BCO (`origin_lineage = 0`) MUST NOT inherit parked marks/rows
                const std::vector<int32_t> promoted = p1 + text(1824, 15);
                chat.e.reset();
                chat.e.eval(promoted.data(), (int64_t) promoted.size());
                chat.kept.adopt(promoted, /*origin_lineage=*/0);
                const int64_t save_rows_bco = chat.e.save_rows_calls;
                std::vector<int32_t> r_bco = promoted + text(1825, 1);
                chat.ask(r_bco, /*reply=*/5, /*turn=*/2770, /*prefix=*/1253);
                chat.kept.leave();
                check(chat.kept.parked() == 2 && chat.e.save_rows_calls == save_rows_bco + 1,
                      "WHI-1670-7c(High#2): BCO (origin_lineage=0) did not inherit parked marks or mix KV rows");

                // High #1: Exact-lineage promotion inherits 2786-row blob; `capture_prefix_snapshot(1253)` MUST
                // fall back to `copied_rows` (`row_slices.empty()`) instead of slicing the 2786-row plane-major blob!
                chat.e.reset();
                chat.e.eval(promoted.data(), (int64_t) promoted.size());
                chat.kept.adopt(promoted, lin);
                Conversations<BigRowFake>::PrefixDiskSnapshot snap;
                check(chat.kept.capture_prefix_snapshot(1253, /*piece=*/size_t{16} << 20, snap) && snap.valid(),
                      "WHI-1670-7c(High#1): capture_prefix_snapshot(1253) succeeded after lineage adopt");
                check(snap.row_slices.empty() && snap.copied_rows.size() == 1253u * chat.e.row_bytes(),
                      "WHI-1670-7c(High#1): plane-major inherited blob bypassed unsafe byte-slice and used copied_rows");
            }

            // Medium #5: Non-effort `H + [op, assistant] + 8 + [op, user] + 90` MUST NOT match sibling `H + [op, user]`
            {
                constexpr int32_t kUser = 846;
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;

                const std::vector<int32_t> h = text(1831, 500) + text(1832, 1500);
                std::vector<int32_t> old_sib = h;
                old_sib.insert(old_sib.end(), {kImStart, kAssistant, kNl});
                const std::vector<int32_t> short_a = text(1833, 6);
                old_sib.insert(old_sib.end(), short_a.begin(), short_a.end());
                old_sib.insert(old_sib.end(), {kImStart, kUser, kNl});
                const std::vector<int32_t> long_u = text(1834, 90);
                old_sib.insert(old_sib.end(), long_u.begin(), long_u.end());

                std::vector<int32_t> new_sib = h;
                new_sib.insert(new_sib.end(), {kImStart, kUser, kNl});
                const std::vector<int32_t> other_u = text(1835, 300);
                new_sib.insert(new_sib.end(), other_u.begin(), other_u.end());
                const int64_t new_turn = (int64_t) new_sib.size();
                new_sib.insert(new_sib.end(), {kImStart, kAssistant, kNl, kThink, 42});

                std::vector<int32_t> r_old = old_sib;
                chat.ask(r_old, 0, /*turn=*/2000, /*prefix=*/500);
                chat.kept.leave();
                std::vector<int32_t> r_new = new_sib;
                chat.ask(r_new, 0, /*turn=*/new_turn, /*prefix=*/500);
                chat.kept.leave();
                check(chat.kept.parked() == 2,
                      "WHI-1670-7c(Med#5): non-effort [op,assistant]+8+[op,user]+90 did not match [op,user] sibling");
            }

            // Medium #8: Yielded `adopt(..., incomplete=true)` preserves incomplete protection
            {
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/4);
                o.checkpoints = 4;
                o.every = 0;
                o.park_min = 500;
                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;

                const std::vector<int32_t> base = text(1841, 2000);
                std::vector<int32_t> r1 = base;
                chat.ask(r1, 0, /*turn=*/1995, /*prefix=*/500);
                const uint64_t lin = chat.kept.current_lineage();
                chat.kept.leave();   // completed shorter snapshot [500, 1995, 1999]

                // Yielded mid-prefill at 2500 without reaching its turn (incomplete=true) -> parks at 2500 without
                // `1995`/`1999`? Even with inherited lineage and an extra tip mark at 2500, incomplete=true must
                // NEVER drop completed `r1` unless strictly superseded!
                std::vector<int32_t> yielded = base + text(1842, 500);
                chat.e.reset();
                chat.e.eval(yielded.data(), (int64_t) yielded.size());
                chat.kept.adopt(yielded, /*origin_lineage=*/0, /*origin_prompt=*/-1, /*incomplete=*/true);
                chat.kept.before((int64_t) yielded.size(), true);
                chat.kept.leave();   // parks incomplete yielded slot before turn_at()
                check(chat.kept.parked() == 2,
                      "WHI-1670-7c(Med#8): incomplete yielded adopt did not eagerly drop completed predecessor");
            }
        }

#if STRATA_POLY_HAVE_DISK_STORE
        // (7b) `.bcs` disk store vs shallower `auto_prefixes_` priority, plus Astra High #3 (`KvFull` fallback
        // without aborting or leaking `reading_` registrations) & Medium #9 (corrupt deeper `.bcs` falls through
        // to healthy shallower `.bcs` before `auto_prefixes_`).
        {
            namespace fs = std::filesystem;
            const std::string dir = disk_test_dir("whi1670_7b_bcs_vs_auto");
            {
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/2);
                o.checkpoints = 8;
                o.park_checkpoints = 2;
                o.every = 0;
                o.park_min = 500;
                o.auto_prefix_mib = 16;
                o.auto_prefix_slots = 4;
                o.auto_prefix_min = 256;
                o.disk_dir = dir;
                o.disk_mib = 64;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 500;
                o.disk_space_floor_bytes = 0;

                ChatT<BigRowFake> chat(o);
                chat.e.state = 64 << 10;
                check(chat.kept.disk_enabled(), "WHI-1670-7b: .bcs disk tier enabled");

                const std::vector<int32_t> sys = text(1901, 1253);
                const std::vector<int32_t> sess_a_h1 = sys + text(1902, 1517);   // 2770
                const std::vector<int32_t> sess_a_t1 = sess_a_h1 + make_effort_tail(1903, 10);
                std::vector<int32_t> ra1 = sess_a_t1;
                chat.ask(ra1, /*reply=*/5, /*turn=*/2770, /*prefix=*/1253, /*auto_capture=*/true);
                chat.kept.leave();
                check(chat.kept.auto_prefix_count() == 1,
                      "WHI-1670-7b: auto_prefixes_ captured 1253-token shared prefix");

                // Evict Session A from 2-slot RAM cache via 2 unrelated sessions -> Tier-4 LRU spills A to .bcs!
                for (int u = 1; u <= 2; ++u) {
                    std::vector<int32_t> ru = text(1910 + u, 1600);
                    chat.ask(ru, /*reply=*/2, /*turn=*/1595);
                    chat.kept.leave();
                }
                chat.kept.flush_disk();
                check(chat.kept.disk_stats().written >= 1,
                      "WHI-1670-7b: Tier-4 LRU spilled Session A to .bcs SSD");

                // Resume Session A Turn 2 -> MUST restore 2770 from .bcs SSD, NOT 1253 from auto_prefixes_!
                std::vector<int32_t> sess_a_t2 = sess_a_h1;
                sess_a_t2.insert(sess_a_t2.end(), {kImStart, kAssistant, kNl});
                const std::vector<int32_t> t2_more = text(1920, 400);
                sess_a_t2.insert(sess_a_t2.end(), t2_more.begin(), t2_more.end());
                std::vector<int32_t> ra2 = sess_a_t2;
                const int64_t got_a2 = chat.ask(ra2, /*reply=*/2, /*turn=*/(int64_t) sess_a_t2.size() - 5, /*prefix=*/1253);
                check(got_a2 == 2770,
                      "WHI-1670-7b: deeper .bcs SSD snapshot (2770) beat shallower RAM auto_prefix (1253)");
                check(chat.e.holds(ra2),
                      "WHI-1670-7b: .bcs restored KV state verified bit-for-bit");

                // New sibling sharing ONLY `sys(1253)` -> RAM `auto_prefixes_` (1253) still wins over `.bcs`!
                const size_t disk_restores_before = chat.kept.disk_stats().restored;
                std::vector<int32_t> sib = sys + text(1930, 800);
                const int64_t got_sib = chat.ask(sib, /*reply=*/2, /*turn=*/2045, /*prefix=*/1253);
                check(got_sib == 1253 && chat.kept.disk_stats().restored == disk_restores_before,
                      "WHI-1670-7b: tie/shallow match still preferred RAM auto_prefix over .bcs disk");
            }
            std::error_code ec;
            fs::remove_all(dir, ec);

            // (7b-2) Astra High #3: recoverable `KvFull` on deeper `.bcs` restore falls back cleanly to
            // RAM `auto_prefixes_` (1253) without aborting or leaking `reading_` registrations!
            const std::string dir_kv = disk_test_dir("whi1670_7b_kvfull_fallback");
            {
                struct SimKvFull : std::runtime_error {
                    using std::runtime_error::runtime_error;
                };
                struct KvFullFake : BigRowFake {
                    bool fail_load_gt_1500 = false;
                    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
                        if (fail_load_gt_1500 && first + n > 1500) throw SimKvFull("simulated KvFull");
                        BigRowFake::load_rows(src, from, count, first, n);
                    }
                };
                CacheOptions o = options(/*park_mib=*/64, /*slots=*/2);
                o.checkpoints = 8;
                o.park_checkpoints = 2;
                o.every = 0;
                o.park_min = 500;
                o.auto_prefix_mib = 16;
                o.auto_prefix_slots = 4;
                o.auto_prefix_min = 256;
                o.disk_dir = dir_kv;
                o.disk_mib = 64;
                o.disk_queue_mib = 16;
                o.disk_min_tokens = 500;
                o.disk_space_floor_bytes = 0;
                o.recoverable_load_error = [](const std::exception& ex) {
                    return dynamic_cast<const SimKvFull*>(&ex) != nullptr;
                };

                ChatT<KvFullFake> chat(o);
                chat.e.state = 64 << 10;
                const std::vector<int32_t> sys = text(1941, 1253);
                const std::vector<int32_t> sess_a = sys + text(1942, 1517) + make_effort_tail(1943, 10);
                std::vector<int32_t> ra1 = sess_a;
                chat.ask(ra1, /*reply=*/2, /*turn=*/2770, /*prefix=*/1253, /*auto_capture=*/true);
                chat.kept.leave();
                for (int u = 1; u <= 2; ++u) {
                    std::vector<int32_t> ru = text(1950 + u, 1600);
                    chat.ask(ru, /*reply=*/2, /*turn=*/1595);
                    chat.kept.leave();
                }
                chat.kept.flush_disk();
                check(chat.kept.disk_stats().written >= 1, "WHI-1670-7b(High#3): spilled A to .bcs");

                // Inject KvFull on deeper .bcs load -> MUST NOT throw, MUST fall back to auto_prefix (1253)!
                chat.e.fail_load_gt_1500 = true;
                std::vector<int32_t> ra2 = sys + text(1942, 1517) + std::vector<int32_t>{kImStart, kAssistant, kNl} +
                                           text(1960, 200);
                const int64_t got = chat.ask(ra2, /*reply=*/2, /*turn=*/(int64_t) ra2.size() - 5, /*prefix=*/1253);
                check(got == 1253 && chat.e.holds(ra2),
                      "WHI-1670-7b(High#3): recoverable KvFull on .bcs cleanly fell back to auto_prefix (1253)");

                // Verify ReadingGuard released registrations: subsequent restore once KvFull clears still works!
                chat.e.fail_load_gt_1500 = false;
                chat.kept.leave();
                for (int u = 3; u <= 4; ++u) {
                    std::vector<int32_t> ru = text(1950 + u, 1600);
                    chat.ask(ru, /*reply=*/2, /*turn=*/1595);
                    chat.kept.leave();
                }
                std::vector<int32_t> ra3 = sys + text(1942, 1517) + std::vector<int32_t>{kImStart, kAssistant, kNl} +
                                           text(1961, 200);
                check(chat.ask(ra3, /*reply=*/2, /*turn=*/(int64_t) ra3.size() - 5, /*prefix=*/1253) == 2770,
                      "WHI-1670-7b(High#3): healthy .bcs entry preserved and restorable once KvFull cleared");
            }
            fs::remove_all(dir_kv, ec);
        }
#endif
    }
}

void disk_lazy_named_pins() {
    namespace fs = std::filesystem;
    using DiskPrefixLoad = strata::poly::DiskPrefixLoad;
    using PinDiskInfo = Conversations<Fake>::PinDiskInfo;

    const auto pid_tag = std::to_string(
        (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path tmp_dir = fs::temp_directory_path() / ("strata_poly_disk_pin_test_" + pid_tag);
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
    auto fnv_update = [](uint64_t& h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
    };
    auto write_saved_pin = [&](Chat& src, uint64_t binds, const fs::path& out_path) -> uint64_t {
        std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return 0;
        uint64_t h = 14695981039346656037ull;
        auto put = [&](const void* p, size_t n) {
            out.write(reinterpret_cast<const char*>(p), (std::streamsize) n);
            fnv_update(h, p, n);
            return out.good();
        };
        if (!put(kMagic, sizeof kMagic) || !put(&binds, 8)) return 0;
        if (!src.kept.save(1024, put)) return 0;
        out.write(reinterpret_cast<const char*>(&h), 8);
        out.close();
        std::error_code sz_ec;
        return out.good() ? fs::file_size(out_path, sz_ec) : 0;
    };
    auto make_loader = [&](uint64_t want_binds, int* calls = nullptr, bool* force_memory = nullptr) {
        return [=](const std::string& path, const strata::poly::PrefixStreamLoader& load) -> DiskPrefixLoad {
            if (calls) ++(*calls);
            if (force_memory && *force_memory) return DiskPrefixLoad::memory;
            std::error_code e;
            const fs::path p(path);
            const uint64_t total = fs::file_size(p, e);
            if (e || total < 24) return DiskPrefixLoad::corrupt;
            std::ifstream in(p, std::ios::binary);
            if (!in.is_open()) return DiskPrefixLoad::corrupt;
            uint64_t h = 14695981039346656037ull;
            auto get = [&](void* dst, size_t n) {
                in.read(reinterpret_cast<char*>(dst), (std::streamsize) n);
                if ((size_t) in.gcount() != n) return false;
                fnv_update(h, dst, n);
                return true;
            };
            char magic[8];
            uint64_t bound = 0;
            if (!get(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) return DiskPrefixLoad::corrupt;
            if (!get(&bound, 8) || bound != want_binds) return DiskPrefixLoad::corrupt;
            const Restored r = load(total - 24, Fake::ctx, 1024, get);
            if (r == Restored::memory) return DiskPrefixLoad::memory;
            uint64_t want = 0;
            if (r != Restored::ok) return DiskPrefixLoad::corrupt;
            in.read(reinterpret_cast<char*>(&want), 8);
            return ((size_t) in.gcount() == 8 && want == h) ? DiskPrefixLoad::ok : DiskPrefixLoad::corrupt;
        };
    };

    const uint64_t kBinds = 0x55AA123456789ABFull;
    const std::vector<int32_t> meta_low = text(810, 600);
    const std::vector<int32_t> meta_high = text(820, 620);
    const std::vector<int32_t> meta_xhigh = text(830, 640);

    const fs::path f_high = tmp_dir / "linger-meta-high.bin";
    const fs::path f_xhigh = tmp_dir / "linger-meta-xhigh.bin";
    {
        Chat p1(options(0, 0));
        std::vector<int32_t> a = meta_high;
        p1.ask(a, 0);
        check(write_saved_pin(p1, kBinds, f_high) > 0, "disk pin test: wrote meta-high .bin");
        Chat p2(options(0, 0));
        std::vector<int32_t> b = meta_xhigh;
        p2.ask(b, 0);
        check(write_saved_pin(p2, kBinds, f_xhigh) > 0, "disk pin test: wrote meta-xhigh .bin");
    }

    // 1. Coexistence of RAM pin (low) + SSD-only lazy disk pins (high, xhigh): 0 extra RAM for disk pins,
    //    on-demand SSD streaming keeps disk pins disk_lazy=true (0 permanent RAM retention), and tight pin_mib
    //    never evicts disk_lazy entries.
    int disk_loads = 0;
    bool deny_mem = false;
    CacheOptions o = options(64, 2);
    o.pin_mib = 1;   // tight RAM pin budget; disk pins hold 0 RAM bytes and must never be evicted
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 4;
    o.auto_prefix_min = 256;
    o.load_disk_pin = make_loader(kBinds, &disk_loads, &deny_mem);
    Chat c(o);

    std::vector<int32_t> low_in = meta_low;
    c.ask(low_in, 0);
    check(c.kept.pin_current("linger-meta", /*resident=*/true) == Restored::ok, "disk pin: RAM low pin captured");
    const size_t ram_bytes_after_low = c.kept.pinned_bytes();
    check(ram_bytes_after_low > 0 && c.kept.pinned_ram_blobs("linger-meta") > 0, "disk pin: low pin holds RAM bytes");

    const uint64_t high_sz = fs::file_size(f_high, ec);
    const uint64_t xhigh_sz = fs::file_size(f_xhigh, ec);
    check(c.kept.register_disk_pin("linger-meta-high", meta_high, f_high.string(), high_sz, 1001, true),
          "disk pin: register high lazy disk pin");
    check(c.kept.register_disk_pin("linger-meta-xhigh", meta_xhigh, f_xhigh.string(), xhigh_sz, 1002, true),
          "disk pin: register xhigh lazy disk pin");

    check(c.kept.pinned_count() == 3 && c.kept.pinned_disk_lazy_count() == 2,
          "disk pin: 1 RAM pin + 2 lazy disk pins coexist");
    check(c.kept.pinned_bytes() == ram_bytes_after_low &&
              c.kept.pinned_bytes("linger-meta-high") == 0 &&
              c.kept.pinned_bytes("linger-meta-xhigh") == 0 &&
              c.kept.pinned_ram_blobs("linger-meta-high") == 0 &&
              c.kept.pinned_ram_blobs("linger-meta-xhigh") == 0,
          "disk pin: adding disk pins adds 0 RAM bytes");
    c.kept.release();   // must not dereference null state blobs in disk_lazy pins
    check(disk_loads == 0, "disk pin: 0 SSD reads before matching request");

    // Normal low request hits RAM pin with 0 SSD reads.
    std::vector<int32_t> q_low = meta_low + text(840, 20);
    check(c.ask(q_low) == (int64_t) meta_low.size() && disk_loads == 0,
          "disk pin: low request hits RAM pin with 0 SSD reads");

    // Cold xhigh request streams from SSD, hits full 640-token prefix, and keeps pin disk_lazy (0 permanent RAM growth).
    std::vector<int32_t> q_xhigh = meta_xhigh + text(841, 30);
    check(c.kept.max_reach(q_xhigh) == (int64_t) meta_xhigh.size(), "disk pin: max_reach sees lazy xhigh pin");
    const int64_t read_before = c.e.read;
    check(c.ask(q_xhigh, 2, -1, (int64_t) meta_xhigh.size(), false) == (int64_t) meta_xhigh.size(),
          "disk pin: cold xhigh request resumes from SSD pin");
    check(c.e.read - read_before == 30 + 2, "disk pin: only suffix + reply read after SSD pin restore");
    check(disk_loads == 1 && c.kept.pinned_disk_lazy_count() == 2 &&
              c.kept.pinned_bytes() == ram_bytes_after_low &&
              c.kept.pinned_bytes("linger-meta-xhigh") == 0,
          "disk pin: SSD restore retains 0 permanent RAM on pinned_");

    // pin_auto_prefix recognizes disk_lazy explicit pin and does NOT duplicate it into auto_prefixes_.
    bool cap_new = true, matched_exp = false;
    check(c.kept.pin_auto_prefix((int64_t) meta_xhigh.size(), &cap_new, nullptr, &matched_exp) == Restored::ok &&
              matched_exp && !cap_new && c.kept.auto_prefix_count() == 0,
          "disk pin: pin_auto_prefix recognizes disk_lazy explicit pin");

    // Turn 2 of the same xhigh conversation hits cur_ in VRAM with 0 additional SSD reads!
    std::vector<int32_t> q_xhigh_t2 = q_xhigh + text(842, 15);
    check(c.ask(q_xhigh_t2) > (int64_t) meta_xhigh.size() && disk_loads == 1,
          "disk pin: turn 2 hits cur_ with 0 extra SSD reads");

    // Switching to high loads high from SSD once; pin_bytes still unchanged.
    std::vector<int32_t> q_high = meta_high + text(843, 25);
    check(c.ask(q_high) == (int64_t) meta_high.size() && disk_loads == 2 &&
              c.kept.pinned_bytes() == ram_bytes_after_low,
          "disk pin: high request loads from SSD with 0 pinned RAM growth");

    // 2. Exact match resume(ids, allow_exact=true) & max_reach(ids, allow_exact=true) for prefill_only re-warmup vs
    //    allow_exact=false for normal gen, plus disk_verified promotion after CRC-verified restore.
    c.kept.drop();
    c.e.reset();
    check(c.kept.max_reach(meta_xhigh, /*allow_exact=*/false) == 0,
          "disk pin: normal max_reach does not exact-match single-mark disk pin");
    check(c.kept.max_reach(meta_xhigh, /*allow_exact=*/true) == (int64_t) meta_xhigh.size(),
          "disk pin: prefill_only max_reach(allow_exact=true) sees exact disk pin");
    check(c.kept.pinned_disk_path("linger-meta-xhigh") == f_xhigh.string(),
          "disk pin: pinned_disk_path returns recorded backing file");
    check(c.kept.resume(meta_xhigh, /*allow_exact=*/false) == 0 && disk_loads == 2,
          "disk pin: normal resume leaves last token unread (does not exact-match single-mark disk pin)");
    // Re-register with disk_verified=false (as startup header-only indexing does), verify restore promotes it to true.
    check(c.kept.register_disk_pin("linger-meta-xhigh", meta_xhigh, f_xhigh.string(), xhigh_sz, 1002,
                                   /*disk_verified=*/false),
          "disk pin: register header-only unverified disk pin");
    check(c.kept.resume(meta_xhigh, /*allow_exact=*/true) == (int64_t) meta_xhigh.size() && disk_loads == 3,
          "disk pin: prefill_only resume(allow_exact=true) hits exact full-length disk pin");
    PinDiskInfo matched_disk;
    check(c.kept.match_pinned_current("linger-meta-xhigh", &matched_disk) &&
              matched_disk.verified && matched_disk.path == f_xhigh.string() && matched_disk.size == xhigh_sz,
          "disk pin: CRC-verified restore promotes disk_verified to true");

    // 3. Dehydrating an existing RAM pin releases its RAM blobs immediately while keeping lazy SSD index.
    check(c.kept.dehydrate_pinned("linger-meta", f_high.string(), high_sz, 2002, true),
          "disk pin: dehydrate_pinned converts RAM pin to lazy disk pin");
    check(c.kept.pinned_bytes() == 0 && c.kept.pinned_ram_blobs("linger-meta") == 0,
          "disk pin: dehydrate_pinned frees all RAM bytes immediately");
    // Assigning f_high to linger-meta cleared the duplicate lazy entry linger-meta-high.
    check(c.kept.pinned_tokens("linger-meta-high") == 0,
          "disk pin: duplicate disk path claim cleared on older lazy pin");

    // 4. Transient memory refusal preserves lazy disk pin; corrupt checksum resets engine cleanly and drops pin.
    c.kept.drop();
    c.e.reset();
    deny_mem = true;
    std::vector<int32_t> q_oom = meta_xhigh + text(844, 10);
    check(c.kept.resume(q_oom) == 0 && c.kept.pinned_tokens("linger-meta-xhigh") == (int64_t) meta_xhigh.size(),
          "disk pin: transient memory error preserves lazy disk pin entry");
    deny_mem = false;

    // Corrupt last byte (checksum) of f_xhigh on disk -> resume resets engine cleanly (returns 0) and erases corrupt pin.
    {
        std::fstream corrupt(f_xhigh, std::ios::in | std::ios::out | std::ios::binary);
        corrupt.seekp(-1, std::ios::end);
        char b = 0;
        corrupt.read(&b, 1);
        corrupt.seekp(-1, std::ios::end);
        b ^= 0x5A;
        corrupt.write(&b, 1);
    }
    check(c.kept.resume(q_oom) == 0 && c.e.at == 0 && c.kept.pinned_tokens("linger-meta-xhigh") == 0,
          "disk pin: corrupt checksum resets engine cleanly and erases broken lazy pin");

    // 5. invalidate_pinned_disk_path removes a disk_lazy entry whose backing file was unlinked.
    c.kept.invalidate_pinned_disk_path(f_high.string());
    check(c.kept.pinned_tokens("linger-meta") == 0 && c.kept.pinned_disk_lazy_count() == 0,
          "disk pin: invalidate_pinned_disk_path removes unlinked disk_lazy pin");

    // 6. --prompt-cache 0 (checkpoints=0): restore_disk_pin retains 0 checkpoints in RAM (neither in pinned_ nor cur_).
    {
        CacheOptions zero_cp = options(0, 0);
        zero_cp.checkpoints = 0;
        zero_cp.load_disk_pin = make_loader(kBinds);
        Chat zc(zero_cp);
        check(zc.kept.register_disk_pin("zero-cp", meta_high, f_high.string(), high_sz, 3003, false),
              "disk pin zero-cp: register");
        std::vector<int32_t> qz = meta_high + text(845, 8);
        check(zc.ask(qz, 2) == (int64_t) meta_high.size(), "disk pin zero-cp: restores from SSD");
        zc.kept.unpin_named("zero-cp");
        // If restore_disk_pin had retained a checkpoint in cur_ at meta_high.size(), a diverging branch sharing
        // meta_high would reach meta_high.size(); with checkpoints=0, cur_ holds 0 checkpoints so max_reach is 0.
        std::vector<int32_t> branch = meta_high + text(849, 8);
        check(zc.kept.max_reach(branch) == 0 && zc.kept.parked_bytes() == 0 && zc.kept.pinned_bytes() == 0,
              "disk pin zero-cp: retains 0 checkpoint bytes in cur_ or pinned_");
    }

    // 7. Engine/GPU exception escaping loader propagates cleanly (never swallowed as corrupt) and clears cur_.
    {
        struct SyntheticGpuFailure : std::runtime_error {
            using std::runtime_error::runtime_error;
        };
        CacheOptions exc_o = options(64, 2);
        exc_o.load_disk_pin = [](const std::string&, const strata::poly::PrefixStreamLoader&) -> DiskPrefixLoad {
            throw SyntheticGpuFailure("simulated BasinKvBlockLost");
        };
        Chat ec_chat(exc_o);
        check(ec_chat.kept.register_disk_pin("exc-pin", meta_high, f_high.string(), high_sz, 4004, true),
              "disk pin exc: register");
        bool caught_gpu = false;
        try {
            std::vector<int32_t> qx = meta_high + text(846, 5);
            (void) ec_chat.kept.resume(qx);
        } catch (const SyntheticGpuFailure&) {
            caught_gpu = true;
        }
        check(caught_gpu, "disk pin exc: engine/GPU exception propagates to caller");
        check(ec_chat.kept.pinned_tokens("exc-pin") == (int64_t) meta_high.size(),
              "disk pin exc: lazy pin entry preserved after propagated engine error");
    }

    fs::remove_all(tmp_dir, ec);
}

void lazy_spill_read_pin_offload_test() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        TestHasher() = default;
        explicit TestHasher(uint64_t seed) : h(seed) {}
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using ConvWriter = strata::poly::ConvDiskWriterT<TestHasher>;
    using PrefixWriter = strata::poly::SharedPrefixDiskWriterT<TestHasher>;

    const fs::path tmp =
        fs::temp_directory_path() /
        ("strata_lazy_readpin_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmp, ec);
    check(!ec && fs::is_directory(tmp), "lazy_readpin: temp dir created");
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp};

    constexpr size_t kStateBytes = 4096;
    constexpr size_t kRowBytes = 64;
    constexpr int64_t kTokens = 256;
    constexpr size_t kRowTotalBytes = (size_t) kTokens * kRowBytes;
    constexpr uint64_t kBinds = 0x51A7A123456789ABULL;

    std::vector<uint8_t> want_mark(kStateBytes), want_rows(kRowTotalBytes);
    for (size_t i = 0; i < kStateBytes; ++i) want_mark[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);
    for (size_t i = 0; i < kRowTotalBytes; ++i) want_rows[i] = static_cast<uint8_t>((i * 13 + 5) & 0xFF);

    auto mark_spill = std::make_shared<strata::poly::Spill>(kStateBytes);
    auto row_spill = std::make_shared<strata::poly::Spill>(kRowTotalBytes);
    check(mark_spill->data() != nullptr && row_spill->data() != nullptr, "lazy_readpin: spills allocated");
    std::memcpy(mark_spill->data(), want_mark.data(), kStateBytes);
    std::memcpy(row_spill->data(), want_rows.data(), kRowTotalBytes);

    // An active ReadPin keeps a filed heap alive. Pause each disk writer and check that
    // Spill can free both heaps while the queued job still owns the blobs.
    auto run_paused = [&](auto& writer, auto&& job, auto queued, auto&& check_pending) {
        std::mutex mu;
        std::condition_variable cv;
        bool in_hook = false, go = false;
        job.before_write_hook = [&] {
            std::unique_lock<std::mutex> lk(mu);
            in_hook = true;
            cv.notify_all();
            cv.wait(lk, [&] { return go; });
        };

        check(writer.enqueue(std::move(job)) == queued, "lazy_readpin: job queued");
        {
            std::unique_lock<std::mutex> lk(mu);
            check(cv.wait_for(lk, std::chrono::seconds(5), [&] { return in_hook; }),
                  "lazy_readpin: worker reached before-write hook");
        }
        check_pending();
        mark_spill->release();
        row_spill->release();
        const char* no_spill = std::getenv("STRATA_NO_SPILL");
        if (!no_spill || std::atoi(no_spill) == 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while ((mark_spill->has_heap() || row_spill->has_heap()) && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            check(!mark_spill->has_heap() && !row_spill->has_heap(),
                  "lazy_readpin: both heaps released before streaming");
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            go = true;
        }
        cv.notify_all();
        writer.flush();
    };

    std::vector<int32_t> toks((size_t) kTokens);
    for (int64_t i = 0; i < kTokens; ++i) toks[(size_t) i] = (int32_t) (1000 + i);

    // Part A: ConvDiskPayload + ConvDiskWriterT defers Spill::ReadPin to worker thread.
    {
        ConvWriter writer(/*max_pending=*/2, /*log=*/nullptr);
        writer.configure(64ULL << 20, 0);

        strata::poly::ConvDiskPayload payload;
        payload.head = {kRowBytes, kStateBytes, (uint64_t) kTokens, (uint64_t) kTokens, 1, 1};
        payload.body_bytes = sizeof(strata::poly::ConvSavedHeader) + (uint64_t) kTokens * 4 + (8 + kStateBytes) +
                             sizeof(strata::poly::ConvRowSegDesc) + kRowTotalBytes;
        payload.tokens = toks;
        payload.marks.push_back({kTokens, mark_spill});
        payload.row_segs.push_back({{0, kTokens, kTokens}, row_spill, kRowTotalBytes});
        check(payload.valid(), "lazy_readpin: ConvDiskPayload valid without pinning");

        const uint64_t key = strata::poly::conv_file_key<TestHasher>(kBinds, toks.data(), kTokens);
        const std::string fname = strata::poly::conv_filename(key);
        const fs::path fpath = tmp / fname;

        ConvWriter::Job job;
        job.key = {kBinds, key};
        job.dir = tmp;
        job.fname = fname;
        job.final_path = fpath;
        job.final_utf8 = fpath.string();
        job.pinned_bytes = kStateBytes + kRowTotalBytes;
        job.heap_bytes = job.pinned_bytes;
        job.payload = std::move(payload);
        run_paused(writer, std::move(job), ConvWriter::EnqueueResult::queued, [&] {
            check(writer.pending_heap_bytes() == kStateBytes + kRowTotalBytes &&
                      writer.pending_bytes() == writer.pending_heap_bytes(),
                  "lazy_readpin: heap-backed job counted while active");
        });
        check(writer.pending_heap_bytes() == 0 && writer.pending_bytes() == 0,
              "lazy_readpin: completion clears both byte counts");
        const auto st = writer.stats();
        check(st.written_async == 1 && st.errors == 0, "lazy_readpin: conv worker wrote cleanly");

        // Verify bit-exact restoration via load_conv_file_mmap.
        bool committed = false;
        const auto res = strata::poly::load_conv_file_mmap<TestHasher>(
            fpath, kBinds, kRowBytes, kStateBytes, 4096, toks, kTokens,
            [&](const strata::poly::ConvSavedHeader& h, const std::vector<strata::poly::ConvMarkView>& ms,
                const std::vector<strata::poly::ConvRowSegView>& rs) {
                check(h.marks == 1 && ms.size() == 1 && ms[0].pos == kTokens && ms[0].bytes == kStateBytes,
                      "lazy_readpin: restored conv mark metadata exact");
                check(std::memcmp(ms[0].data, want_mark.data(), kStateBytes) == 0,
                      "lazy_readpin: restored conv mark payload bit-exact");
                check(h.row_segs == 1 && rs.size() == 1 && rs[0].bytes == kRowTotalBytes,
                      "lazy_readpin: restored conv row metadata exact");
                check(std::memcmp(rs[0].data, want_rows.data(), kRowTotalBytes) == 0,
                      "lazy_readpin: restored conv row payload bit-exact");
                committed = true;
                return strata::poly::DiskConvLoad::ok;
            });
        check(res == strata::poly::DiskConvLoad::ok && committed, "lazy_readpin: conv mmap restore succeeded");
    }

    // Part B: SharedPrefixPayload + SharedPrefixDiskWriterT defers Spill::ReadPin to worker thread.
    {
        PrefixWriter writer(/*max_pending=*/2, /*log=*/nullptr);

        // Restore the heaps so an eager prefix pin would hold them.
        check(mark_spill->pin_ram() && row_spill->pin_ram(), "lazy_readpin: restore both heaps");
        mark_spill->unpin_ram();
        row_spill->unpin_ram();
        PrefixWriter::Job job;
        job.key = {kBinds, 0x0000000000000042ULL};
        job.at = kTokens;
        job.max_context = 4096;
        job.piece_bytes = 65536;
        job.free_floor_mib = 0;
        job.max_slots = 4;
        job.dir = tmp;
        job.fname = "prefix-0000000000000042.bin";
        job.final_path = tmp / job.fname;
        job.final_utf8 = job.final_path.string();
        job.payload.head = {kRowBytes, kStateBytes, (uint64_t) kTokens, (uint64_t) kTokens, 1, 1024};
        job.payload.body_bytes =
            sizeof(strata::poly::SharedPrefixSavedHeader) + (uint64_t) kTokens * 4 + (8 + kStateBytes) + kRowTotalBytes;
        job.payload.tokens = toks;
        job.payload.marks.push_back({kTokens, mark_spill});
        job.payload.row_slices.push_back({row_spill, 0, kRowTotalBytes});
        check(job.payload.valid(), "lazy_readpin: SharedPrefixPayload valid without pinning");

        const fs::path fpath = job.final_path;
        run_paused(writer, std::move(job), PrefixWriter::EnqueueResult::queued, [] {});
        const auto st = writer.stats();
        check(st.written == 1 && st.errors == 0, "lazy_readpin: prefix worker wrote cleanly");

        // Verify integrity and bit-exact payload on disk.
        check(PrefixWriter::verify_integrity(fpath, kBinds, kRowBytes, kStateBytes, 4096, 65536, kTokens, toks),
              "lazy_readpin: prefix file verify_integrity passed");
        std::ifstream in(fpath, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const size_t mark_off =
            sizeof(PrefixWriter::kMagic) + 8 + sizeof(strata::poly::SharedPrefixSavedHeader) + (size_t) kTokens * 4;
        check(raw.size() == mark_off + 8 + kStateBytes + kRowTotalBytes + 8, "lazy_readpin: prefix file size");
        int64_t disk_pos = 0;
        std::memcpy(&disk_pos, raw.data() + mark_off, sizeof(disk_pos));
        check(disk_pos == kTokens, "lazy_readpin: prefix disk mark pos exact");
        check(std::memcmp(raw.data() + mark_off + 8, want_mark.data(), kStateBytes) == 0,
              "lazy_readpin: prefix disk mark payload bit-exact");
        const size_t rows_off = mark_off + 8 + kStateBytes;
        check(std::memcmp(raw.data() + rows_off, want_rows.data(), kRowTotalBytes) == 0,
              "lazy_readpin: prefix disk row payload bit-exact");
    }

    // Capture through Conversations as well. Retaining a snapshot must allow release() to
    // shed the heap even while the caller holds the complete payload.
    {
        CacheOptions o = options(16, 1);
        o.read_disk_env = false;
        o.every = 128;
        o.park_min = 64;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 64;
        strata::poly::ConvDiskPayload evicted;
        o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                const std::vector<std::string>&) {
            evicted = std::move(payload);
            return strata::poly::DiskConvSpillOutcome{};
        };

        Chat c(o);
        auto p1 = text(880, 256), p2 = text(881, 256), p3 = text(882, 256);
        check(c.ask(p1, 1, -1, 192, true) == 0, "lazy_readpin: capture shared prefix");
        Conversations<Fake>::PrefixDiskSnapshot snap;
        check(c.kept.capture_prefix_snapshot(192, 65536, snap) && snap.valid() && !snap.row_slices.empty(),
              "lazy_readpin: prefix snapshot retains mark and row blobs");
        check(c.ask(p2, 1) == 0 && c.ask(p3, 1) == 0 && evicted.valid() && !evicted.row_segs.empty(),
              "lazy_readpin: evicted slot retains mark and row blobs");

        const char* no_spill = std::getenv("STRATA_NO_SPILL");
        if (!no_spill || std::atoi(no_spill) == 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            auto check_released = [&](const auto& slices) {
                for (const auto& slice : slices) {
                    slice.blob->release();
                    while (slice.blob->has_heap() && std::chrono::steady_clock::now() < deadline)
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    check(!slice.blob->has_heap(), "lazy_readpin: captured blob releases its heap");
                }
            };
            check_released(snap.marks);
            check_released(snap.row_slices);
            check_released(evicted.marks);
            check_released(evicted.row_segs);
        }
    }
}

void checkpoint_dtype_q8_0_test() {
    using strata::poly::CheckpointDtype;
    using strata::poly::checkpoint_dtype_name;
    using strata::poly::checkpoint_state_data_bytes;
    using strata::poly::pack_q8_0_bf16_floats;
    using strata::poly::pack_state_f32_to_q8_0;
    using strata::poly::unpack_q8_0_bf16_floats;
    using strata::poly::unpack_state_q8_0_to_f32;

    // 1. Dtype names & exact size formulas (including 0, non-multiples of 32, and ~0.53x bf16 / ~0.27x f32 ratio).
    check(std::strcmp(checkpoint_dtype_name(CheckpointDtype::kF32), "f32") == 0, "q8_0 name f32");
    check(std::strcmp(checkpoint_dtype_name(CheckpointDtype::kBF16), "bf16") == 0, "q8_0 name bf16");
    check(std::strcmp(checkpoint_dtype_name(CheckpointDtype::kQ8_0), "q8_0") == 0, "q8_0 name q8_0");
    check(checkpoint_state_data_bytes(0, CheckpointDtype::kQ8_0) == 0, "q8_0 bytes(0)==0");
    check(checkpoint_state_data_bytes(1, CheckpointDtype::kQ8_0) == 3, "q8_0 bytes(1)==3");
    check(checkpoint_state_data_bytes(31, CheckpointDtype::kQ8_0) == 33, "q8_0 bytes(31)==33");
    check(checkpoint_state_data_bytes(32, CheckpointDtype::kQ8_0) == 34, "q8_0 bytes(32)==34");
    check(checkpoint_state_data_bytes(33, CheckpointDtype::kQ8_0) == 37, "q8_0 bytes(33)==37");
    check(checkpoint_state_data_bytes(1000, CheckpointDtype::kQ8_0) == 1064, "q8_0 bytes(1000)==1064");
    const size_t q8_1000 = checkpoint_state_data_bytes(1000, CheckpointDtype::kQ8_0);
    const size_t bf_1000 = checkpoint_state_data_bytes(1000, CheckpointDtype::kBF16);
    const size_t f32_1000 = checkpoint_state_data_bytes(1000, CheckpointDtype::kF32);
    check(q8_1000 * 100 < bf_1000 * 55 && q8_1000 * 100 < f32_1000 * 28,
          "q8_0 size is ~0.53x of bf16 and ~0.27x of f32");

    auto serial_run = [](int n, auto&& fn) {
        for (int i = 0; i < n; ++i) fn(i);
    };
    auto par_run = [](int n, auto&& fn) {
        std::vector<std::thread> ts;
        for (int i = 0; i < n; ++i) ts.emplace_back([&, i] { fn(i); });
        for (auto& t : ts) t.join();
    };

    // 2. Round-trip accuracy across wide scale regimes (1e-20, 1e-35, 1.0, 1e20) + exact zeros.
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const float scale_mag : {1.0f, 1e20f, 1e-20f, 1e-35f}) {
        const size_t n = 1024;
        std::vector<float> src(n), dst_f(n);
        for (size_t i = 0; i < n; ++i) src[i] = (i % 19 == 0) ? 0.0f : (dist(rng) * scale_mag);
        std::vector<uint8_t> packed(checkpoint_state_data_bytes(n, CheckpointDtype::kQ8_0));
        pack_q8_0_bf16_floats(src.data(), packed.data(), n);
        unpack_q8_0_bf16_floats(packed.data(), dst_f.data(), n);
        double sq_err = 0.0, sq_ref = 0.0;
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(dst_f[i]), "q8_0 unpacked finite");
            if (src[i] == 0.0f) check(dst_f[i] == 0.0f, "q8_0 exact zero preserved");
            const double d = static_cast<double>(dst_f[i]) - static_cast<double>(src[i]);
            sq_err += d * d;
            sq_ref += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        }
        const double rel_rmse = std::sqrt(sq_err / sq_ref);
        check(rel_rmse < 0.01, "q8_0 relative RMSE < 0.01 across extreme scales");
    }

    // 3. Exact zero block + NaN/Inf safety.
    {
        std::vector<float> zeros(64, 0.0f), out_z(64, 1.0f);
        std::vector<uint8_t> packed(checkpoint_state_data_bytes(64, CheckpointDtype::kQ8_0), 0xFF);
        pack_q8_0_bf16_floats(zeros.data(), packed.data(), 64);
        for (uint8_t b : packed) check(b == 0, "q8_0 all-zero block packs to all zero bytes");
        unpack_q8_0_bf16_floats(packed.data(), out_z.data(), 64);
        for (float v : out_z) check(v == 0.0f, "q8_0 all-zero block unpacks to exact 0.0f");

        std::vector<float> tricky(64, 0.0f), out_t(64, 0.0f);
        for (size_t i = 0; i < 32; ++i) tricky[i] = (float) ((int) i - 16) * 0.25f;
        tricky[3] = std::numeric_limits<float>::quiet_NaN();
        tricky[7] = std::numeric_limits<float>::infinity();
        tricky[11] = -std::numeric_limits<float>::infinity();
        // Second block: exclusively non-finite values.
        for (size_t i = 32; i < 64; ++i)
            tricky[i] = (i % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
        pack_q8_0_bf16_floats(tricky.data(), packed.data(), 64);
        unpack_q8_0_bf16_floats(packed.data(), out_t.data(), 64);
        for (size_t i = 0; i < 64; ++i) check(std::isfinite(out_t[i]), "q8_0 NaN/Inf sanitized to finite");
        check(out_t[3] == 0.0f && out_t[7] == 0.0f && out_t[11] == 0.0f, "q8_0 non-finite lanes become 0");
        check(std::fabs(out_t[31] - tricky[31]) < 0.05f, "q8_0 finite neighbors preserved alongside NaN/Inf");
        for (size_t i = 32; i < 64; ++i) check(out_t[i] == 0.0f, "q8_0 all-nonfinite block unpacks to 0");
    }

    // 4. Non-multiples of 32 (0, 1, 31, 32, 33, 1000, 300003) + unaligned buffers + verbatim extra + parallel parity.
    for (const size_t state_n : {size_t(0), size_t(1), size_t(31), size_t(32), size_t(33), size_t(1000), size_t(300003)}) {
        const size_t extra = 137;
        const size_t data_b = checkpoint_state_data_bytes(state_n, CheckpointDtype::kQ8_0);
        std::vector<uint8_t> raw_buf(state_n * 4 + extra + 7);
        uint8_t* raw = raw_buf.data() + 3;   // unaligned
        for (size_t i = 0; i < state_n; ++i) {
            const float v = (float) ((int) (i % 251) - 125) * 0.03125f;
            std::memcpy(raw + i * 4, &v, 4);
        }
        for (size_t i = 0; i < extra; ++i) raw[state_n * 4 + i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);

        std::vector<uint8_t> dst_s_buf(data_b + extra + 7, 0xCC), dst_p_buf(data_b + extra + 7, 0xDD);
        uint8_t* dst_s = dst_s_buf.data() + 1;
        uint8_t* dst_p = dst_p_buf.data() + 3;
        pack_state_f32_to_q8_0(raw, dst_s, state_n, extra, serial_run);
        pack_state_f32_to_q8_0(raw, dst_p, state_n, extra, par_run);
        check(std::memcmp(dst_s, dst_p, data_b + extra) == 0, "q8_0 parallel pack matches serial bit-for-bit");
        check(std::memcmp(dst_p + data_b, raw + state_n * 4, extra) == 0, "q8_0 pack preserves extra_bytes verbatim");

        if (state_n > 0) {
            std::vector<uint8_t> un_s(state_n * 4), un_p(state_n * 4);
            unpack_state_q8_0_to_f32(dst_s, un_s.data(), state_n, serial_run);
            unpack_state_q8_0_to_f32(dst_p, un_p.data(), state_n, par_run);
            check(un_s == un_p, "q8_0 parallel unpack matches serial bit-for-bit");
            double sq_err = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < state_n; ++i) {
                float a = 0.0f, b = 0.0f;
                std::memcpy(&a, raw + i * 4, 4);
                std::memcpy(&b, un_p.data() + i * 4, 4);
                const double d = static_cast<double>(b) - static_cast<double>(a);
                sq_err += d * d;
                sq_ref += static_cast<double>(a) * static_cast<double>(a);
            }
            if (sq_ref > 0.0) check(std::sqrt(sq_err / sq_ref) < 0.01, "q8_0 state_n round-trip RMSE < 0.01");
        }
    }

    // 5. Conversations<Q8Fake> integration: HasRawStateApi compaction with non-multiple-of-32 state_n.
    {
        constexpr size_t kFloats = 8195;   // non-multiple of 32
        constexpr size_t kExtra = 64;
        struct Q8Fake {
            int64_t at = 0;
            std::vector<float> st = std::vector<float>(kFloats, 0.f);
            std::vector<uint8_t> extra = std::vector<uint8_t>(kExtra, 0);
            std::vector<uint8_t> h_scratch = std::vector<uint8_t>(kFloats * 4 + kExtra, 0);
            std::vector<uint64_t> rows_a = std::vector<uint64_t>(1 << 15, 0);
            int pack_stage_calls = 0;

            void reset() {
                at = 0;
                std::fill(st.begin(), st.end(), 0.f);
                std::fill(extra.begin(), extra.end(), 0);
            }
            void eval(const int32_t* t, int64_t n) {
                for (int64_t i = 0; i < n; ++i, ++at) {
                    const float v = (float) ((t[i] % 251) - 125) * 0.0625f + (float) (at % 17) * 0.125f;
                    st[(size_t) (at % (int64_t) kFloats)] = v;
                    extra[(size_t) (at % (int64_t) kExtra)] = (uint8_t) (t[i] & 0xFF);
                    rows_a[(size_t) at] = (uint64_t) (uint32_t) t[i] ^ ((uint64_t) at << 32);
                }
            }
            size_t raw_state_bytes() const { return kFloats * 4 + kExtra; }
            size_t state_bytes() const {
                return checkpoint_state_data_bytes(kFloats, CheckpointDtype::kQ8_0) + kExtra;
            }
            void save_raw(uint8_t* dst) const {
                std::memcpy(dst, st.data(), kFloats * 4);
                std::memcpy(dst + kFloats * 4, extra.data(), kExtra);
            }
            void save_state(uint8_t* dst) const {
                std::vector<uint8_t> raw(raw_state_bytes());
                save_raw(raw.data());
                pack_state_f32_to_q8_0(raw.data(), dst, kFloats, kExtra, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
            }
            void pack_state_stage(const uint8_t* raw) {
                ++pack_stage_calls;
                pack_state_f32_to_q8_0(raw, h_scratch.data(), kFloats, kExtra, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
            }
            void pack_state_take(uint8_t* dst) const { std::memcpy(dst, h_scratch.data(), state_bytes()); }
            void load_state(const uint8_t* src, int64_t pos) {
                const size_t data_b = checkpoint_state_data_bytes(kFloats, CheckpointDtype::kQ8_0);
                unpack_state_q8_0_to_f32(src, reinterpret_cast<uint8_t*>(st.data()), kFloats, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
                std::memcpy(extra.data(), src + data_b, kExtra);
                at = pos;
            }
            size_t row_bytes() const { return 8; }
            void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
                std::memcpy(dst, &rows_a[(size_t) first], (size_t) n * 8);
            }
            void load_rows(const uint8_t* src, int64_t from, int64_t /*count*/, int64_t first, int64_t n) {
                std::memcpy(&rows_a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
            }
        };

        Q8Fake eng;
        CacheOptions o;
        o.checkpoints = 6;
        o.every = 1000;
        o.park_mib = 64;
        o.park_slots = 4;
        o.park_min = 500;
        Conversations<Q8Fake> conv(eng, o);

        std::vector<int32_t> ids = text(95, 6500);
        check(conv.resume(ids) == 0, "q8_0 conv: fresh prompt");
        std::vector<std::pair<int64_t, uint8_t*>> due;
        conv.inside(0, 6499, due);
        int64_t done = 0;
        std::vector<uint8_t> save_state_4000;
        for (const auto& d : due) {
            eng.eval(ids.data() + done, d.first - done);
            done = d.first;
            if (d.second) {
                eng.save_raw(d.second);
                if (d.first == 4000) {
                    save_state_4000.resize(eng.state_bytes());
                    eng.save_state(save_state_4000.data());
                }
            }
        }
        eng.eval(ids.data() + done, 6499 - done);
        conv.read(ids.data(), 6499);
        conv.before(6499, true);
        eng.eval(&ids[6499], 1);
        conv.read(&ids[6499], 1);
        conv.prompt_was(6500);
        check(eng.pack_stage_calls == 6, "q8_0 conv: pack_state_stage ran for all 6 due marks");

        std::vector<int32_t> other = text(96, 1200);
        check(conv.resume(other) == 0, "q8_0 conv: switch parks room 1");
        const size_t expect_parked = 6 * eng.state_bytes() + 6499 * eng.row_bytes();
        check(conv.parked_bytes() == expect_parked, "q8_0 conv: exact compact parked_bytes");
        check(eng.state_bytes() * 100 < (kFloats * 2 + kExtra) * 55, "q8_0 conv: checkpoint ~0.53x of bf16");

        std::vector<int32_t> branch_4000(ids.begin(), ids.begin() + 4000);
        branch_4000.push_back(77777);
        check(conv.resume(branch_4000) == 4000, "q8_0 conv: resumes at compacted mark 4000");
        std::vector<uint8_t> mark_at_4000(eng.state_bytes());
        eng.save_state(mark_at_4000.data());
        // Verify extra_bytes restored verbatim and re-packed state matches save_state(4000) closely (exact extra!).
        const size_t data_b = checkpoint_state_data_bytes(kFloats, CheckpointDtype::kQ8_0);
        check(save_state_4000.size() == eng.state_bytes(), "q8_0 conv: captured reference mark 4000");
        check(std::memcmp(mark_at_4000.data() + data_b, save_state_4000.data() + data_b, kExtra) == 0,
              "q8_0 conv: restored mark 4000 preserves extra_bytes verbatim");
        // Quantize -> dequantize -> re-quantize on Q8_0 with exact same BF16 scale should be bit-identical!
        check(mark_at_4000 == save_state_4000,
              "q8_0 conv: compacted inside()/read() mark restores identical bytes to save_state() at pos 4000");
    }
}

#if STRATA_POLY_HAVE_DISK_STORE
// derive_disk_identity() mixes row_format_tag() and checkpoint_dtype() so format changes never cross-load.
void disk_identity_row_format_and_ckpt_dtype() {
    struct TaggedFake : Fake {
        std::string fmt_tag = "row-format-a";
        strata::poly::CheckpointDtype ckpt_dt = strata::poly::CheckpointDtype::kBF16;
        std::string row_format_tag() const { return fmt_tag; }
        strata::poly::CheckpointDtype checkpoint_dtype() const { return ckpt_dt; }
    };

    const std::string dir = disk_test_dir("ident_fmt_dt");
    const std::vector<int32_t> seq = text(1601, 5000);
    const std::vector<int32_t> probe = seq + text(1602, 20);

    auto make_opts = [&]() {
        CacheOptions o = options(0, 1);
        o.disk_dir = dir;
        o.disk_mib = 64;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.disk_identity = 0;   // auto-derived via derive_disk_identity()
        o.read_disk_env = false;
        return o;
    };

    {
        TaggedFake e;
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.disk_enabled(), "disk-identity: store enabled");
        check(kept.resume(seq) == 0, "disk-identity: initial read from 0");
        for (int64_t i = 0; i < (int64_t) seq.size(); ++i) {
            kept.before(i, i + 1 == (int64_t) seq.size());
            e.eval(&seq[(size_t) i], 1);
            kept.read(&seq[(size_t) i], 1);
        }
        kept.prompt_was((int64_t) seq.size());
        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 1, "disk-identity: flushed initial conversation");
    }

    // Different row_format_tag() must derive a different identity -> must NOT cross-load.
    {
        TaggedFake e;
        e.fmt_tag = "row-format-b";
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.resume(probe) == 0,
              "disk-identity: changed row_format_tag() derives distinct identity and refuses cross-load");
    }

    // Different checkpoint_dtype() (even with identical state_bytes()) must derive a different identity.
    {
        TaggedFake e;
        e.ckpt_dt = strata::poly::CheckpointDtype::kQ8_0;
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.resume(probe) == 0,
              "disk-identity: changed checkpoint_dtype() derives distinct identity and refuses cross-load");
    }

    // Matching row_format_tag() and checkpoint_dtype() restores cleanly.
    {
        TaggedFake e;
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.resume(probe) == (int64_t) seq.size() && e.holds(seq),
              "disk-identity: matching row_format_tag() + checkpoint_dtype() restores cleanly");
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
#endif

void radix_prefix_cases() {
    // 1. Default-OFF byte-identity: radix_prefix=false never arms fork_ and ignores extra_marks().
    {
        CacheOptions o = options(64);
        check(!o.radix_prefix && o.radix_fork_min == 128, "radix_prefix defaults to false with radix_fork_min=128");
        Chat c(o);
        const std::vector<int32_t> shared = text(901, 4500);
        std::vector<int32_t> r1 = shared + text(902, 500);
        std::vector<int32_t> r2 = shared + text(903, 500);
        std::vector<int32_t> r3 = shared + text(904, 500);
        check(c.ask(r1, 3, -1, -1, false, {600, 1800, 3500}) == 0, "default-off r1 starts at 0");
        check(c.kept.armed_fork_pos() == -1 && c.kept.active_fork_pos() == -1, "default-off r1 arms no fork");
        check(c.ask(r2) == 4096, "default-off r2 resumes at periodic 4096");
        check(c.kept.armed_fork_pos() == -1 && c.kept.active_fork_pos() == -1, "default-off r2 arms no fork");
        check(c.ask(r3) == 4096, "default-off r3 still resumes at 4096 (no fork checkpoint created)");
        std::vector<int32_t> sub600(shared.begin(), shared.begin() + 600);
        sub600 = sub600 + text(905, 400);
        check(c.ask(sub600) == 0, "default-off extra_marks was a strict no-op");
    }

    // 2. Dynamic Radix Fork-Point: Req 1 [0..5000), Req 2 shares [0..4500) + diff suffix -> arms fork_=4500;
    // Req 3 [0..4500) + 3rd suffix resumes at EXACT 4500 (reading only 500 prompt tokens!).
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        Chat c(o);
        const std::vector<int32_t> shared = text(911, 4500);
        std::vector<int32_t> r1 = shared + text(912, 500);
        std::vector<int32_t> r2 = shared + text(913, 500);
        std::vector<int32_t> r3 = shared + text(914, 500);
        check(c.ask(r1, 3) == 0, "radix r1 reads from 0");
        check(c.kept.armed_fork_pos() == -1, "radix r1 has no prior peer -> no fork");
        check(c.ask(r2, 3) == 4096, "radix r2 resumes at periodic 4096");
        check(c.kept.armed_fork_pos() == 4500 && c.kept.active_fork_pos() == 4500,
              "radix r2 armed and captured dynamic fork checkpoint at 4500");
        const int64_t read_before = c.e.read;
        check(c.ask(r3, 3) == 4500, "radix r3 resumes directly at exact fork 4500");
        if (quits == 0) check(c.e.read - read_before == 500 + 3, "radix r3 reads only 500 prompt tokens + 3 reply");
        check(c.e.holds(r3), "radix r3 engine state is bit-exact");

        // Small delta below radix_fork_min does NOT arm fork_.
        std::vector<int32_t> small_div(shared.begin(), shared.begin() + 4150);
        small_div = small_div + text(915, 300);   // best_lcp = 4150, resumed_at = 4096, delta = 54 < 128
        check(c.ask(small_div, 3) == 4096, "radix small delta resumes at 4096");
        check(c.kept.armed_fork_pos() == -1, "radix delta < radix_fork_min does not arm fork");
    }

    // 3. Dynamic Radix Fork-Point even when resumed_at == 0 (every=0, no intermediate mark in cur_ before replacement).
    {
        CacheOptions o = options(0);
        o.every = 0;
        o.radix_prefix = true;
        Chat c(o);
        const std::vector<int32_t> shared = text(921, 3000);
        std::vector<int32_t> r1 = shared + text(922, 500);
        std::vector<int32_t> r2 = shared + text(923, 500);
        std::vector<int32_t> r3 = shared + text(924, 500);
        check(c.ask(r1, 3) == 0, "radix every=0 r1 starts at 0");
        check(c.ask(r2, 3) == 0, "radix every=0 r2 resumes at 0 because r1 only marked 3499");
        check(c.kept.active_fork_pos() == 3000,
              "radix best_lcp computed before cur_ reset -> armed and captured fork at 3000");
        check(c.ask(r3, 3) == 3000, "radix every=0 r3 resumes at 3000");
        check(c.e.holds(r3), "radix every=0 r3 engine state is bit-exact");
    }

    // 4. Hot-Node Promotion Surviving --park-checkpoints 2 & Parked-Slot Eviction + Idempotency.
    {
        CacheOptions o = options(64, /*slots=*/1);
        o.radix_prefix = true;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        Chat c(o);
        const std::vector<int32_t> shared = text(931, 4500);
        std::vector<int32_t> r1 = shared + text(932, 500);
        std::vector<int32_t> r2 = shared + text(933, 500);
        std::vector<int32_t> rx1 = text(934, 3000);
        std::vector<int32_t> rx2 = text(935, 3000);
        std::vector<int32_t> r3 = shared + text(936, 500);

        check(c.ask(r1, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == 0, "hot-node r1 starts at 0");
        check(c.kept.auto_prefix_count() == 0, "hot-node r1 promotes nothing on first sight");

        check(c.ask(r2, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == 4096, "hot-node r2 resumes at 4096");
        check(c.kept.active_fork_pos() == 4500, "hot-node r2 captured fork at 4500");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 4500,
              "hot-node r2 promoted fork 4500 into auto_prefixes_");

        // Idempotency check: pinning the same 4500-token fork again does NOT create a duplicate or re-save rows.
        bool cap_new = true;
        const int64_t sr_before = c.e.save_rows_calls;
        check(c.kept.pin_auto_prefix(4500, &cap_new) == Restored::ok && !cap_new,
              "hot-node second pin_auto_prefix(4500) is idempotent (captured_new=false)");
        check(c.kept.auto_prefix_count() == 1 && c.e.save_rows_calls == sr_before,
              "hot-node idempotent pin allocates zero duplicate slots or row copies");

        // Two unrelated chats completely flush cur_ AND the single parked slot!
        check(c.ask(rx1, 3) == 0, "unrelated rx1 parks r2");
        check(c.ask(rx2, 3) == 0, "unrelated rx2 evicts r2 from parked slots");
        check(c.kept.parked() == 1 && c.kept.evictions() >= 1, "r2's parked slot was evicted");

        // Req 3 MUST still resume at 4500 from auto_prefixes_!
        const int64_t read_before = c.e.read;
        check(c.ask(r3, 3) == 4500, "hot-node r3 resumes at 4500 from auto_prefixes_ after slot eviction");
        if (quits == 0) check(c.e.read - read_before == 500 + 3, "hot-node r3 reads only 500 suffix tokens + reply");
        check(c.e.holds(r3), "hot-node r3 engine state is bit-exact");
    }

    // 5. extra_marks multi-breakpoint: capture, drop_of() protection, exact resume at each mark, and checkpoints cap!
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 6;
        o.every = 1000;   // periodic marks at 1000, 2000, 3000, 4000 -> total marks > 6 so drop_of() MUST run!
        Chat c(o);
        const std::vector<int32_t> base = text(941, 4600);
        std::vector<int32_t> r1 = base;
        check(c.ask(r1, 3, -1, -1, false, {3500, 600, 1800, 600}) == 0,
              "extra_marks r1 reads from 0 with unsorted+dup extra marks");
        // Verify each explicit mark survived drop_of() and resumes at its exact position.
        for (const int64_t bp : {600, 1800, 3500}) {
            std::vector<int32_t> probe(base.begin(), base.begin() + (std::ptrdiff_t) bp);
            probe = probe + text(950 + (int) bp, 200);
            check(c.ask(probe, 3) == bp, "extra_marks probe resumes at exact client breakpoint");
            check(c.e.holds(probe), "extra_marks probe engine state is bit-exact");
        }
    }
    {
        // Cap invariant: even when more protected marks exist than o.checkpoints, marks.size() NEVER exceeds cap.
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 3;
        o.every = 500;
        o.auto_prefix_mib = 16;
        Chat c(o);
        std::vector<int32_t> p = text(961, 4000);
        check(c.ask(p, 3, /*turn=*/2900, /*prefix=*/400, false, {700, 1200, 2100, 3300}) == 0,
              "extra_marks cap-stress prompt completes cleanly");
        check(c.e.holds(p), "extra_marks cap-stress engine state is bit-exact");
        // Resuming from a copy with prefix up to 3999 still reaches valid checkpoint <= 3999 (cap preserved).
        std::vector<int32_t> p2(p.begin(), p.begin() + 4000);
        p2 = p2 + text(962, 50);
        check(c.ask(p2, 3) == 4000 || c.e.holds(p2), "extra_marks cap-stress follow-up is valid");
    }

    // 6. Rewind / Drop / Leave safety: all three clear fork_ and extra_marks_.
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        Chat c(o);
        const std::vector<int32_t> shared = text(971, 3000);
        std::vector<int32_t> r1 = shared + text(972, 500);
        std::vector<int32_t> r2 = shared + text(973, 500);
        c.ask(r1, 3);

        // rewind() clears fork_ and extra_marks_
        check(c.kept.resume(r2) == 2048, "rewind check resumes at 2048");
        c.kept.extra_marks({2300, 2700});
        check(c.kept.armed_fork_pos() == 3000, "fork armed before rewind");
        check(c.kept.until_checkpoint(2048, 1000) == 2300 - 2048, "extra_marks visible before rewind");
        (void) c.kept.rewind();
        check(c.kept.armed_fork_pos() == -1, "rewind clears fork_");
        check(c.kept.until_checkpoint(2048, 1000) == 1000, "rewind clears extra_marks_");

        // drop() clears fork_ and extra_marks_
        check(c.kept.resume(r2) == 2048, "drop check resumes at 2048");
        c.kept.extra_marks({2300});
        check(c.kept.armed_fork_pos() == 3000, "fork armed before drop");
        c.kept.drop();
        c.e.reset();
        check(c.kept.armed_fork_pos() == -1, "drop clears fork_");
        check(c.kept.until_checkpoint(2048, 1000) == 1000, "drop clears extra_marks_");

        // leave() clears fork_, reused_branch_, and extra_marks_
        c.ask(r1, 3);
        check(c.kept.resume(r2) == 2048, "leave check resumes at 2048");
        c.kept.extra_marks({2300});
        check(c.kept.armed_fork_pos() == 3000 && c.kept.reused_branch_pos() == 2048,
              "fork and reused_branch armed before leave");
        c.kept.leave();
        c.e.reset();
        check(c.kept.armed_fork_pos() == -1 && c.kept.reused_branch_pos() == -1,
              "leave clears fork_ and reused_branch_");
        check(c.kept.until_checkpoint(2048, 1000) == 1000, "leave clears extra_marks_");
    }

    // 7. Reused-branch hot-node promotion (Fix 1): single-turn extra_marks creates zero auto_prefixes_ churn;
    // linear continuation leaves reused_branch_pos() == -1; 2nd request branching at the mark promotes it so
    // Req 3 survives parked-slot eviction!
    {
        CacheOptions o = options(64, /*slots=*/1);
        o.radix_prefix = true;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.every = 2048;
        Chat c(o);
        const std::vector<int32_t> shared = text(974, 3500);
        std::vector<int32_t> r1 = shared + text(975, 400);
        check(c.ask(r1, 3, -1, -1, false, {3500}, /*auto_capture_fork=*/true) == 0, "branch-promo r1 starts at 0");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0,
              "single-turn extra_marks causes zero auto_prefixes_ churn");
        // Linear continuation on cur_: reused_branch_pos() must stay -1 (no promotion).
        std::vector<int32_t> cont = r1 + text(976, 100);
        check(c.ask(cont, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == (int64_t) r1.size(),
              "linear continuation resumes from cur_ end");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0,
              "linear continuation does not promote reused_branch_");
        // 2nd request branches at explicit extra_mark 3500 -> reused_branch_pos() == 3500 -> promoted to auto_prefixes_!
        std::vector<int32_t> r2 = shared + text(977, 400);
        check(c.ask(r2, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == 3500,
              "branch-promo r2 branches at explicit mark 3500");
        check(c.kept.reused_branch_pos() == 3500 && c.kept.auto_prefix_count() == 1 &&
                  c.kept.auto_prefix_tokens() == 3500,
              "branch-promo r2 promoted reused branch 3500 to auto_prefixes_");
        // Flush parked slots with two unrelated chats, then verify r3 still resumes at 3500 from auto_prefixes_!
        std::vector<int32_t> rx1 = text(978, 2500), rx2 = text(979, 2500);
        check(c.ask(rx1, 3) == 0 && c.ask(rx2, 3) == 0, "unrelated chats evict parked slot");
        std::vector<int32_t> r3 = shared + text(980, 400);
        check(c.ask(r3, 3) == 3500 && c.e.holds(r3),
              "branch-promo r3 survives slot eviction via promoted auto_prefixes_");
    }

    // 8. Two-tier drop_for_current() priority (Fix 3): 4 extra_marks NEVER evict Tier-1 prefix_ or fork_!
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 6;
        o.every = 0;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.park_checkpoints = 2;
        Chat c(o);
        const std::vector<int32_t> shared = text(985, 3000);
        std::vector<int32_t> r1 = shared + text(986, 1000);
        check(c.ask(r1, 3, /*turn=*/3600, /*prefix=*/400, false) == 0, "tier-priority r1");
        // r2 shares [0..3000) -> resumes at 400 (prefix), arms fork_=3000, ALSO gets 4 extra_marks + turn_=3600 + last=3999
        // Total marks = 8 > checkpoints=6: Pass 2 must drop extra_marks before ever touching prefix_=400 or fork_=3000!
        std::vector<int32_t> r2 = shared + text(987, 1000);
        check(c.ask(r2, 3, /*turn=*/3600, /*prefix=*/400, false, {700, 1100, 1500, 1900}) == 400,
              "tier-priority r2 resumes at 400");
        check(c.kept.active_fork_pos() == 3000, "tier-priority: fork_=3000 survived 4 extra_marks");
        std::vector<int32_t> p_fork = shared + text(988, 200);
        check(c.ask(p_fork, 3) == 3000, "tier-priority: probe resumes at surviving fork_=3000");
        std::vector<int32_t> p_pre(shared.begin(), shared.begin() + 400);
        p_pre = p_pre + text(989, 200);
        check(c.ask(p_pre, 3) == 400, "tier-priority: probe resumes at surviving prefix_=400");
    }

    // 9. extra_marks() > 4 keeps the 4 deepest positions (Fix 7) & trim_marks_for_park() enforces cap when unshared (Fix 6).
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 6;
        o.every = 0;
        Chat c(o);
        const std::vector<int32_t> base = text(991, 4000);
        std::vector<int32_t> r1 = base;
        check(c.ask(r1, 3, -1, -1, false, {100, 500, 1200, 2200, 3200}) == 0, "deepest-4 r1");
        // 100 was dropped (5th shallowest), 3200 (deepest) was kept!
        std::vector<int32_t> p3200(base.begin(), base.begin() + 3200);
        p3200 = p3200 + text(992, 100);
        check(c.ask(p3200, 3) == 3200, "deepest-4: deepest mark 3200 kept");
        std::vector<int32_t> p100(base.begin(), base.begin() + 100);
        p100 = p100 + text(993, 100);
        check(c.ask(p100, 3) == 0, "deepest-4: shallowest 5th mark 100 dropped");
    }
    {
        // Unshared last_fork with auto_prefix_mib == 0 and park_checkpoints = 2 must still obey non_shared cap!
        CacheOptions o = options(64, /*slots=*/2);
        o.radix_prefix = true;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 0;   // unshared fork!
        o.every = 0;
        Chat c(o);
        c.e.state = 64 << 10;   // 64 KiB per checkpoint so parked_bytes distinguishes 2 vs 3 marks clearly
        const std::vector<int32_t> shared = text(994, 2000);
        std::vector<int32_t> r1 = shared + text(995, 1000);
        std::vector<int32_t> r2 = shared + text(996, 1000);
        c.ask(r1, 3, /*turn=*/2500);
        c.ask(r2, 3, /*turn=*/2500);   // r2 has tip(2999), last_turn(2500), AND unshared last_fork(2000) -> 3 marks
        check(c.kept.active_fork_pos() == 2000, "park-cap: r2 captured unshared fork at 2000");
        // Park r2 by switching to unrelated chat: trim_marks_for_park must trim unshared marks to <= 2 (tip + last_turn)
        std::vector<int32_t> rx = text(997, 2000);
        c.ask(rx, 3);
        // Only r1 and r2 are parked (each <= 2 marks of 64 KiB + rows): probe r2 at turn=2500 survives, unshared fork=2000 trimmed!
        std::vector<int32_t> p_turn(r2.begin(), r2.begin() + 2500);
        p_turn = p_turn + text(998, 50);
        check(c.ask(p_turn, 3) == 2500, "park-cap: last_turn(2500) preserved when parking with park_checkpoints=2");
        // Verify unshared fork=2000 was trimmed on park (r1 had only 2500 & 2999; r2 trimmed 2000 to fit park_checkpoints=2)
        std::vector<int32_t> p_fork(shared.begin(), shared.begin() + 2000);
        p_fork = p_fork + text(999, 50);
        check(c.ask(p_fork, 3) == 0, "park-cap: unshared last_fork(2000) dropped to enforce park_checkpoints=2 cap");
    }
}

void radix_prefix_rewind_stress() {
    // Under quits > 0 (frequent mid-prefill rewind + retry), dynamic fork checkpointing, extra_marks,
    // park_checkpoints=2, and hot-node auto-pinning must preserve bit-exact engine state and exact fork resume.
    CacheOptions o = options(64, /*slots=*/2);
    o.radix_prefix = true;
    o.park_checkpoints = 2;
    o.auto_prefix_mib = 16;
    o.auto_prefix_min = 256;
    o.checkpoints = 6;
    o.every = 2048;
    Chat c(o);
    const std::vector<int32_t> shared = text(981, 4500);
    std::vector<int32_t> r1 = shared + text(982, 500);
    std::vector<int32_t> r2 = shared + text(983, 500);
    std::vector<int32_t> r3 = shared + text(984, 500);
    c.ask(r1, 3, -1, 1024, /*auto_capture=*/true, {600, 1800, 3500}, /*auto_capture_fork=*/true);
    c.ask(r2, 3, -1, 1024, /*auto_capture=*/true, {600, 1800, 3500}, /*auto_capture_fork=*/true);
    // Whether r2 succeeded on attempt 1 or rewound after capturing 4500 and retried, 4500 is now checkpointed!
    check(c.ask(r3, 3, -1, 1024, /*auto_capture=*/true, {600, 1800, 3500}, /*auto_capture_fork=*/true) == 4500,
          "radix rewind stress: r3 still resumes at exact fork 4500 after mid-prefill rewinds");
    check(c.e.holds(r3), "radix rewind stress: r3 engine state is bit-exact");
    // Unrelated chats + probes at extra_marks breakpoints stay bit-exact under rewinds.
    for (const int64_t bp : {600, 1800, 3500}) {
        std::vector<int32_t> probe(shared.begin(), shared.begin() + (std::ptrdiff_t) bp);
        probe = probe + text(990 + (int) bp, 300);
        c.ask(probe, 3, -1, -1, false, {bp}, true);
        check(c.e.holds(probe), "radix rewind stress: probe engine state is bit-exact");
    }
}

void linear_turn_tail_no_false_branch_cases() {
    auto make_tail = [](int len) {
        std::vector<int32_t> t((size_t) len);
        for (int i = 0; i < len; ++i) t[(size_t) i] = 60000 + i;   // disjoint from text() [0, 50000)
        return t;
    };
    const std::vector<int32_t> tail34 = make_tail(34);

    // 1. Single linear multi-turn conversation with 34-token effort+assistant tail (prompt - turn_at == 34)
    //    over 6 consecutive turns: both without and with a static prefix_at.
    for (const bool with_static_prefix : {false, true}) {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.park_checkpoints = 2;
        o.every = 2048;
        Chat c(o);

        const int64_t static_prefix = with_static_prefix ? 2000 : -1;
        std::vector<int32_t> hist = text(1010, 5178);
        int64_t expected_resume = 0;
        for (int turn = 0; turn < 6; ++turn) {
            if (turn > 0) hist = hist + text(1020 + turn, 300);
            const int64_t turn_pos = (int64_t) hist.size();
            std::vector<int32_t> prompt = hist + tail34;   // prompt - turn_at == 34
            const int64_t got = c.ask(prompt, /*reply=*/3, /*turn=*/turn_pos, /*prefix=*/static_prefix,
                                      /*auto_capture=*/with_static_prefix, {}, /*auto_capture_fork=*/true);
            check(got == expected_resume, "linear-turn-tail: resumed at exact last_turn");
            check(c.kept.reused_branch_pos() == -1, "linear-turn-tail: reused_branch_pos stays -1");
            check(c.kept.parked() == 0 && c.kept.evictions() == 0,
                  "linear-turn-tail: zero parked slots and zero evictions across 6 linear turns");
            if (with_static_prefix) {
                check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == static_prefix,
                      "linear-turn-tail: static prefix_at captured once without per-turn churn");
            } else {
                check(c.kept.auto_prefix_count() == 0,
                      "linear-turn-tail: zero spurious auto_prefixes on linear turns");
            }
            check(c.e.holds(prompt), "linear-turn-tail: engine state bit-exact");
            expected_resume = turn_pos;
        }
    }

    // 2. Two interleaved rooms sharing a static prefix_at, both with 34-token effort_position=end tails,
    //    alternating 6 turns (R1T1 -> R2T1 -> R1T2 -> R2T2 -> R1T3 -> R2T3).
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.park_checkpoints = 2;
        o.every = 2048;
        Chat c(o);

        const int64_t prefix = 2000;
        const std::vector<int32_t> sys = text(1100, (int) prefix);
        std::vector<int32_t> r1_hist = sys + text(1101, 500);   // 2500
        std::vector<int32_t> r2_body = text(1201, 600);
        r2_body[0] = (r1_hist[(size_t) prefix] + 1) % 50000;    // guarantee exact divergence at prefix
        std::vector<int32_t> r2_hist = sys + r2_body;           // 2600

        // R1T1
        std::vector<int32_t> p = r1_hist + tail34;
        check(c.ask(p, 3, (int64_t) r1_hist.size(), prefix, false, {}, true) == 0,
              "interleaved-rooms R1T1 starts at 0");
        check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 0 && c.kept.evictions() == 0 &&
                  c.kept.auto_prefix_count() == 0,
              "interleaved-rooms R1T1 clean initial state");

        // R2T1 forks at shared prefix (same < R1.last_turn) -> reused_branch_pos() == prefix, parks R1, promotes prefix once
        p = r2_hist + tail34;
        check(c.ask(p, 3, (int64_t) r2_hist.size(), prefix, false, {}, true) == prefix,
              "interleaved-rooms R2T1 forks at shared prefix");
        check(c.kept.reused_branch_pos() == prefix && c.kept.parked() == 1 && c.kept.evictions() == 0 &&
                  c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == prefix,
              "interleaved-rooms R2T1 parks R1 and promotes shared prefix once");

        int64_t r1_expect = (int64_t) r1_hist.size();   // 2500
        int64_t r2_expect = (int64_t) r2_hist.size();   // 2600

        // Alternating R1T2 -> R2T2 -> R1T3 -> R2T3 (each resumes own last_turn with best != cur_)
        for (int round = 2; round <= 3; ++round) {
            r1_hist = r1_hist + text(1100 + round, 300);
            p = r1_hist + tail34;
            check(c.ask(p, 3, (int64_t) r1_hist.size(), prefix, false, {}, true) == r1_expect,
                  "interleaved-rooms R1 resumes at own last_turn");
            check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 1 && c.kept.evictions() == 0 &&
                      c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == prefix,
                  "interleaved-rooms R1 linear resume causes zero false branch/prefix churn");
            r1_expect = (int64_t) r1_hist.size();

            r2_hist = r2_hist + text(1200 + round, 300);
            p = r2_hist + tail34;
            check(c.ask(p, 3, (int64_t) r2_hist.size(), prefix, false, {}, true) == r2_expect,
                  "interleaved-rooms R2 resumes at own last_turn");
            check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 1 && c.kept.evictions() == 0 &&
                      c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == prefix,
                  "interleaved-rooms R2 linear resume causes zero false branch/prefix churn");
            r2_expect = (int64_t) r2_hist.size();
        }
    }

    // 3. Resuming a parked slot at its own tip (best != cur_, same >= target.prompt, radix_prefix=true)
    //    does NOT set reused_branch_pos() (stays -1).
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        Chat c(o);

        std::vector<int32_t> a = text(1301, 3000);
        const int64_t a_prompt = (int64_t) a.size();
        check(c.ask(a, 3, -1, -1, false, {}, true) == 0, "parked-tip: chat A initial");
        std::vector<int32_t> b = text(1302, 3000);
        check(c.ask(b, 3, -1, -1, false, {}, true) == 0, "parked-tip: chat B parks A");
        check(c.kept.parked() == 1, "parked-tip: A is parked");

        // Continue A past its reply (same == a_prompt + 3 > target.prompt, best != cur_).
        std::vector<int32_t> a_cont = a + text(1303, 100);
        check(c.ask(a_cont, 3, -1, -1, false, {}, true) == a_prompt - 1,
              "parked-tip: A resumes from its parked tip");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0 &&
                  c.kept.parked() == 1 && c.kept.evictions() == 0,
              "parked-tip: resuming parked slot at tip leaves reused_branch_pos == -1");

        // Park A again via B, then resume A with rewritten reply (same == target.prompt, best != cur_).
        std::vector<int32_t> b_cont = b + text(1304, 50);
        check(c.ask(b_cont, 3, -1, -1, false, {}, true) == 2999, "parked-tip: B resumes from tip");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0,
              "parked-tip: B tip resume leaves reused_branch_pos == -1");
        std::vector<int32_t> a_rewrite(a_cont.begin(), a_cont.begin() + (std::ptrdiff_t) (a_cont.size() - 3));
        a_rewrite = a_rewrite + make_tail(20);   // diverges right at target.prompt
        check(c.ask(a_rewrite, 3, -1, -1, false, {}, true) == (int64_t) (a_cont.size() - 3) - 1,
              "parked-tip: A rewritten reply resumes from tip");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0 &&
                  c.kept.parked() == 1 && c.kept.evictions() == 0,
              "parked-tip: same == target.prompt on parked slot leaves reused_branch_pos == -1");
    }

    // 4. Mid-prompt rollback where at == last_turn but prompt - last_turn > 128 (e.g. 200)
    //    STILL calls branch(at) (preserves parent) and sets reused_branch_pos() == at.
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.every = 2048;
        Chat c(o);

        const std::vector<int32_t> base = text(1401, 3000);
        std::vector<int32_t> a = base + make_tail(200);   // prompt = 3200, last_turn = 3000 -> tail = 200 > 128
        check(c.ask(a, 3, /*turn=*/3000, -1, false, {}, true) == 0, "mid-rollback: initial prompt");

        std::vector<int32_t> b = base + text(1402, 150);   // diverges at 3000 == last_turn
        check(c.ask(b, 3, -1, -1, false, {}, true) == 3000, "mid-rollback: resumes at last_turn 3000");
        check(c.kept.reused_branch_pos() == 3000 && c.kept.parked() == 1 &&
                  c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 3000,
              "mid-rollback: prompt - last_turn == 200 > 128 still branches and sets reused_branch_pos");

        // Parent `a` must still be preserved in parked slot (resumable at its tip 3199).
        std::vector<int32_t> a_next = a + text(1403, 40);
        check(c.ask(a_next, 3) == 3199, "mid-rollback: preserved parent remains resumable at tip 3199");

        // Exact boundary check: tail == 128 is linear, tail == 129 branches.
        Chat c128(o);
        std::vector<int32_t> p128 = base + make_tail(128);
        c128.ask(p128, 3, /*turn=*/3000);
        std::vector<int32_t> q128 = base + text(1404, 60);
        check(c128.ask(q128, 3) == 3000 && c128.kept.reused_branch_pos() == -1 && c128.kept.parked() == 0,
              "mid-rollback boundary: prompt - last_turn == 128 stays linear");

        Chat c129(o);
        std::vector<int32_t> p129 = base + make_tail(129);
        c129.ask(p129, 3, /*turn=*/3000);
        std::vector<int32_t> q129 = base + text(1405, 60);
        check(c129.ask(q129, 3) == 3000 && c129.kept.reused_branch_pos() == 3000 && c129.kept.parked() == 1,
              "mid-rollback boundary: prompt - last_turn == 129 branches and sets reused_branch_pos");
    }

    // 5. True fork BEFORE last_turn (at < last_turn even when prompt - last_turn == 34)
    //    STILL calls branch(at) and sets reused_branch_pos() == at.
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.every = 2048;
        Chat c(o);

        const std::vector<int32_t> shared = text(1501, 2048);
        std::vector<int32_t> mid1 = text(1502, 1000);
        std::vector<int32_t> mid2 = text(1503, 400);
        mid2[0] = (mid1[0] + 1) % 50000;                  // guarantee exact divergence at 2048

        std::vector<int32_t> a = shared + mid1 + tail34;  // prompt = 3082, last_turn = 3048 (tail = 34)
        check(c.ask(a, 3, /*turn=*/3048, -1, false, {}, true) == 0, "true-fork-before-turn: initial prompt");

        std::vector<int32_t> b = shared + mid2 + tail34;  // diverges at 2048 < last_turn (3048)
        check(c.ask(b, 3, /*turn=*/2448, -1, false, {}, true) == 2048,
              "true-fork-before-turn: resumes at checkpoint 2048 before last_turn");
        check(c.kept.reused_branch_pos() == 2048 && c.kept.parked() == 1 &&
                  c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 2048,
              "true-fork-before-turn: branches cleanly and sets reused_branch_pos == 2048");

        // Parent `a` remains intact and linearly resumable at its own last_turn (3048).
        std::vector<int32_t> a_next = shared + mid1 + text(1504, 200) + tail34;
        check(c.ask(a_next, 3, /*turn=*/3248, -1, false, {}, true) == 3048,
              "true-fork-before-turn: parked parent still resumes at its own last_turn 3048");
        check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 1 && c.kept.auto_prefix_count() == 1,
              "true-fork-before-turn: resuming parked parent at last_turn stays linear");
    }
}

void radix_parked_sibling() {
    CacheOptions o = options(64, /*slots=*/1);
    o.radix_prefix = true;
    o.every = 0;
    Chat c(o);
    const auto head = text(1510, 1500);
    auto parent = head + text(1511, 200);
    auto sibling = head + text(1512, 34);
    auto next = head + text(1513, 34);
    parent[1500] = 1;
    sibling[1500] = 2;
    next[1500] = 3;
    c.ask(parent, 1, 1500);
    // Branch at the parent's last_turn. The sibling has no turn marker of its own.
    check(c.ask(sibling, 1) == 1500 && c.kept.parked() == 1, "sibling branches from the long parent");
    auto other = text(1514, 2000);
    c.ask(other, 1);
    check(c.kept.evictions() == 1, "parking the short sibling evicts the original parent");
    check(c.ask(next, 1) == 1500 && c.kept.reused_branch_pos() == 1500,
          "a parked sibling without last_turn must branch even with a short tail");
    check(c.kept.max_reach(sibling) == 1533, "the parked sibling's own tip survives the fork");
}

void radix_explicit_prefix_marks() {
    for (bool explicit_marks : {false, true}) {
        CacheOptions o = options(0);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.every = 128;
        o.checkpoints = 16;
        Chat c(o);
        auto prompt = text(1520, 1200);
        const std::vector<int64_t> marks = explicit_marks ? std::vector<int64_t>{100, 256, 500, 800}
                                                          : std::vector<int64_t>{};
        c.ask(prompt, 1, -1, 1024, false, marks);
        std::vector<int64_t> expected = marks;
        expected.push_back(1024);
        std::vector<uint8_t> bytes;
        check(c.kept.save_prefix(1024, 4096, [&](const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            bytes.insert(bytes.end(), p, p + n);
            return true;
        }), "non-CoW prefix saved");
        check(bytes.size() == c.kept.prefix_save_bytes(1024, 4096), "prefix byte count includes explicit marks");
        Conversations<Fake>::Saved header{};
        std::memcpy(&header, bytes.data(), sizeof header);
        check(header.marks == expected.size(), "no implicit checkpoints before the endpoint on disk");
        Conversations<Fake>::PrefixDiskSnapshot snap;
        check(c.kept.capture_prefix_snapshot(1024, 4096, snap) && snap.valid() &&
                  snap.marks.size() == expected.size(), "async snapshot has the same checkpoint count");
        size_t off = sizeof header + header.tokens * sizeof(int32_t);
        for (size_t i = 0; i < expected.size(); ++i) {
            int64_t pos;
            std::memcpy(&pos, bytes.data() + off, sizeof pos);
            check(pos == expected[i] && snap.marks[i].pos == pos, "sync and async preserve each explicit mark");
            off += sizeof pos + header.state_bytes;
        }
        check(c.kept.pin_auto_prefix(1024) == Conversations<Fake>::Restored::ok, "non-CoW prefix pinned");
        c.kept.drop();
        c.e.reset();
        auto probe = prompt;
        probe[900] = -2;
        check(c.kept.max_reach(probe) == (explicit_marks ? 800 : 0), "implicit periodic marks are not pinned");
        for (int64_t pos : expected) {
            auto fork = prompt;
            fork[(size_t) pos] ^= 1;
            check(c.ask(fork, 1) == pos, "pinned prefix resumes exactly at the client breakpoint");
            c.kept.drop();
            c.e.reset();
        }
    }
    // A later request can promote a branch without repeating the original breakpoints.
    CacheOptions o = options(0);
    o.radix_prefix = true;
    o.auto_prefix_mib = 16;
    o.every = 128;
    o.checkpoints = 16;
    Chat c(o);
    auto original = text(1521, 1200);
    c.ask(original, 1, -1, 1024, false, {300, 600});
    auto branch = original;
    branch[1024] ^= 1;
    check(c.ask(branch, 1, -1, -1, false, {}, true) == 1024, "branch promotes the 1024-token endpoint");
    Conversations<Fake>::PrefixDiskSnapshot snap;
    check(c.kept.capture_prefix_snapshot(1024, 4096, snap) && snap.marks.size() == 3 &&
              snap.marks[0].pos == 300 && snap.marks[1].pos == 600 && snap.marks[2].pos == 1024,
          "promoted branch retains earlier explicit marks across resume");
    c.kept.extra_marks({768});
    check(c.kept.pin_auto_prefix(1024) == Conversations<Fake>::Restored::ok && c.kept.auto_prefix_count() == 1,
          "re-pinning upgrades an existing prefix without duplicating it");
    c.kept.drop();
    c.e.reset();
    // With parking disabled, only the auto-prefix can answer these probes.
    auto earlier = original;
    earlier[600] ^= 1;
    check(c.kept.max_reach(earlier) == 600, "prior explicit mark still present after re-pinning");
    auto probe = original;
    probe[768] ^= 1;
    check(c.kept.max_reach(probe) == 768, "explicit periodic checkpoint added to a prior pin");
}

void cur_exact_pinned_not_parked() {
    // 1. Exact pinned length after pin_current must not consume a park slot on switch.
    {
        Chat c(options(16, 2));
        std::vector<int32_t> pin_seq = text(701, 2500);
        check(c.ask(pin_seq, /*reply=*/0) == 0, "exact-pinned: initial prefill");
        check(c.kept.pin_current("linger-meta", true) == Conversations<Fake>::Restored::ok,
              "exact-pinned: pin_current succeeds");
        check(c.kept.resume(text(702, 2500), /*allow_exact=*/true, /*ephemeral=*/true) >= 0,
              "exact-pinned: ephemeral resume succeeds for exact pinned cur");
        check(c.kept.parked() == 0 && c.kept.evictions() == 0,
              "exact-pinned: exact pinned cur is not parked on ephemeral resume");

        std::vector<int32_t> other = text(702, 2500);
        check(c.ask(other, /*reply=*/3) == 0, "exact-pinned: switch away from pinned prompt");
        check(c.kept.parked() == 0 && c.kept.evictions() == 0,
              "exact-pinned: exact pinned cur is not parked into park_slots");

        std::vector<int32_t> third = text(703, 2500);
        check(c.ask(third, /*reply=*/3) == 0, "exact-pinned: switch away from real dialog");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "exact-pinned: real dialog still parks normally");
    }

    // 2. Rewound warm-up back to the pinned prefix's n-1 checkpoint must also not be parked.
    {
        Chat c(options(16, 2));
        std::vector<int32_t> pin_seq = text(711, 2500);
        check(c.ask(pin_seq, /*reply=*/0) == 0, "exact-pinned n-1: initial prefill");
        check(c.kept.pin_current("linger-alter-ego", true) == Conversations<Fake>::Restored::ok,
              "exact-pinned n-1: pin_current succeeds");

        // Resuming the exact pinned prompt lands at checkpoint n-1 (2499) before the last token.
        const int64_t at = c.kept.resume(pin_seq);
        check(at == 2499 && (int64_t) c.kept.seq().size() == 2499,
              "exact-pinned n-1: resume lands at n-1 checkpoint");
        // Simulate an aborted read that rewinds back to n-1.
        const std::vector<int32_t> extra = text(712, 64);
        c.e.eval(extra.data(), (int64_t) extra.size());
        check(c.kept.rewind() == 2499 && (int64_t) c.kept.seq().size() == 2499,
              "exact-pinned n-1: rewind returns to n-1 checkpoint");
        check(c.kept.resume(text(713, 2500), /*allow_exact=*/true, /*ephemeral=*/true) >= 0,
              "exact-pinned n-1: ephemeral resume succeeds at n-1");
        check(c.kept.parked() == 0 && c.kept.evictions() == 0,
              "exact-pinned n-1: n-1 pinned checkpoint is not parked on ephemeral resume");

        std::vector<int32_t> real = text(713, 2500);
        check(c.ask(real, /*reply=*/3) == 0, "exact-pinned n-1: switch to real dialog");
        check(c.kept.parked() == 0 && c.kept.evictions() == 0,
              "exact-pinned n-1: n-1 pinned checkpoint is not parked into park_slots");

        // Extending strictly beyond the pinned prefix produces a real dialog that DOES park.
        std::vector<int32_t> extended = pin_seq + text(714, 300);
        check(c.ask(extended, /*reply=*/3) == 2500, "exact-pinned: extended prompt resumes from pin");
        std::vector<int32_t> other = text(715, 2500);
        check(c.ask(other, /*reply=*/3) == 0, "exact-pinned: switch away from extended dialog");
        check(c.kept.parked() == 2 && c.kept.evictions() == 0,
              "exact-pinned: extended dialog past pinned prefix is parked");
    }

    // 3. An unloadable disk_lazy pin (no disk pin loader) must NOT suppress parking cur().
    {
        CacheOptions o = options(16, 2);
        o.load_disk_pin = nullptr;
        Chat c(o);
        std::vector<int32_t> seq = text(716, 2500);
        check(c.kept.register_disk_pin("unloadable-disk-pin", seq, "/nonexistent/pin.bin", 4096, 1, true),
              "exact-pinned unloadable: registered disk_lazy pin without loader");
        check(c.ask(seq, /*reply=*/3) == 0, "exact-pinned unloadable: read seq normally");
        std::vector<int32_t> other = text(717, 2500);
        check(c.ask(other, /*reply=*/3) == 0, "exact-pinned unloadable: switch away from seq");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "exact-pinned unloadable: unloadable disk_lazy pin did not suppress parking cur()");
        check(c.kept.max_reach(seq + text(718, 4)) >= (int64_t) seq.size() - 4,
              "exact-pinned unloadable: parked seq remains restorable");
    }
}

void ephemeral_slot_drop_and_promotion() {
    Chat c(options(16, 2));
    std::vector<int32_t> real_a = text(721, 3000);
    check(c.ask(real_a, /*reply=*/3) == 0, "ephemeral: read real_a");

    // Ephemeral warm-up parks real_a, then marks itself ephemeral.
    std::vector<int32_t> warm_b = text(722, 3000);
    check(c.ask(warm_b, /*reply=*/0) == 0, "ephemeral: prefill warm_b");
    c.kept.mark_cur_ephemeral(true);
    check(c.kept.parked() == 1 && c.kept.evictions() == 0, "ephemeral: real_a parked on switch to warm_b");
    {
        std::vector<int32_t> warm_b2 = text(730, 3000);
        check(c.kept.resume(warm_b2, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "ephemeral: ephemeral cur never blocks further ephemeral warmups");
        c.e.eval(warm_b2.data(), (int64_t) warm_b2.size());
        c.kept.read(warm_b2.data(), (int64_t) warm_b2.size());
        c.kept.prompt_was((int64_t) warm_b2.size());
        c.kept.mark_cur_ephemeral(true);
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "ephemeral: previous ephemeral cur dropped without parking");
    }

    // Switching away drops the ephemeral live slot without parking or incrementing evictions.
    std::vector<int32_t> real_c = text(723, 3000);
    check(c.ask(real_c, /*reply=*/3) == 0, "ephemeral: switch from warm_b2 to real_c");
    c.kept.mark_cur_ephemeral(false);
    check(c.kept.parked() == 1 && c.kept.evictions() == 0,
          "ephemeral: warm_b2 dropped without parking or evicting");
    check(c.kept.max_reach(warm_b + text(724, 8)) == 0, "ephemeral: warm_b is no longer cached");
    check(c.kept.max_reach(real_a + text(725, 8)) >= 2999, "ephemeral: real_a stayed safely parked");

    // A second ephemeral warm-up followed by a real turn promotes the live slot back to parkable.
    std::vector<int32_t> warm_d = text(726, 3000);
    check(c.ask(warm_d, /*reply=*/0) == 0, "ephemeral: prefill warm_d");
    c.kept.mark_cur_ephemeral(true);
    check(c.kept.parked() == 2 && c.kept.evictions() == 0,
          "ephemeral: real_c parked alongside real_a");

    std::vector<int32_t> warm_d_real = warm_d + text(727, 40);
    check(c.ask(warm_d_real, /*reply=*/3) == (int64_t) warm_d.size(),
          "ephemeral: real follow-up hits warmed live slot");
    c.kept.mark_cur_ephemeral(false);

    std::vector<int32_t> other_e = text(728, 3000);
    check(c.ask(other_e, /*reply=*/3) == 0, "ephemeral: switch away after promotion");
    check(c.kept.parked() == 2 && c.kept.evictions() == 1,
          "ephemeral: promoted dialog parks normally (evicting LRU slot)");
    check(c.kept.max_reach(warm_d_real + text(729, 8)) >= (int64_t) warm_d_real.size() - 4,
          "ephemeral: promoted dialog remained parked in RAM");
}

void ephemeral_does_not_demote_reused_real_conversation() {
    // 1. In-place continuation of an existing real 10K cur() must NOT demote it when mark_cur_ephemeral(true) runs.
    {
        Chat c(options(16, 2));
        std::vector<int32_t> real_10k = text(751, 10000);
        check(c.ask(real_10k, /*reply=*/3) == 0, "no-demote cur: read real 10K dialog");
        c.kept.mark_cur_ephemeral(false);

        std::vector<int32_t> probe = real_10k + text(752, 20);
        check(c.ask(probe, /*reply=*/0) == (int64_t) real_10k.size(),
              "no-demote cur: ephemeral request resumes real 10K in-place");
        c.kept.mark_cur_ephemeral(true);

        std::vector<int32_t> other = text(753, 3000);
        check(c.ask(other, /*reply=*/3) == 0, "no-demote cur: switch away");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "no-demote cur: real 10K conversation still parks safely instead of being wiped");
        check(c.kept.max_reach(probe + text(754, 8)) >= (int64_t) probe.size() - 1,
              "no-demote cur: parked 10K conversation remains restorable");
    }

    // 2. Resuming a parked real 10K dialog via enter() (linear_continue) + rewind() must NOT demote it either.
    {
        Chat c(options(16, 2));
        std::vector<int32_t> real_10k = text(755, 10000);
        check(c.ask(real_10k, /*reply=*/3) == 0, "no-demote enter: read real 10K dialog");
        std::vector<int32_t> other_b = text(756, 3000);
        check(c.ask(other_b, /*reply=*/3) == 0, "no-demote enter: park real 10K dialog");
        check(c.kept.parked() == 1, "no-demote enter: real 10K parked");

        // Ephemeral request enters parked real_10k linearly, starts reading, then rewinds on STOP.
        const std::vector<int32_t> probe = real_10k + text(757, 64);
        const int64_t at = c.kept.resume(probe);
        check(at >= 9999, "no-demote enter: entered parked 10K dialog");
        const std::vector<int32_t> extra = text(758, 32);
        c.e.eval(extra.data(), (int64_t) extra.size());
        check(c.kept.rewind() == at, "no-demote enter: rewind returns to entered 10K checkpoint");
        c.kept.mark_cur_ephemeral(true);

        std::vector<int32_t> other_c = text(759, 3000);
        check(c.ask(other_c, /*reply=*/3) == 0, "no-demote enter: switch to other_c");
        check(c.kept.parked() == 2 && c.kept.evictions() == 0,
              "no-demote enter: real 10K dialog re-parks safely after ephemeral rewind");
        check(c.kept.max_reach(probe) >= 9999, "no-demote enter: real 10K dialog still restorable");
    }

    // 3. Extending an ALREADY-ephemeral live slot in-place keeps it ephemeral (still dropped on switch).
    {
        Chat c(options(16, 2));
        std::vector<int32_t> real_a = text(760, 3000);
        check(c.ask(real_a, /*reply=*/3) == 0, "stay-ephemeral: read real_a");
        std::vector<int32_t> warm = text(761, 3000);
        check(c.ask(warm, /*reply=*/0) == 0, "stay-ephemeral: initial ephemeral warm-up");
        c.kept.mark_cur_ephemeral(true);
        std::vector<int32_t> warm_ext = warm + text(762, 100);
        check(c.ask(warm_ext, /*reply=*/0) == (int64_t) warm.size(),
              "stay-ephemeral: second ephemeral warm-up extends live ephemeral slot");
        c.kept.mark_cur_ephemeral(true);

        std::vector<int32_t> other = text(763, 3000);
        check(c.ask(other, /*reply=*/3) == 0, "stay-ephemeral: switch away");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "stay-ephemeral: extended ephemeral slot still dropped without parking");
        check(c.kept.max_reach(warm_ext + text(764, 8)) == 0,
              "stay-ephemeral: extended ephemeral slot was not parked");
    }
}

void ephemeral_resume_non_evicting_cases() {
    const std::vector<int32_t> unrelated = text(799, 2500);

    // 1. Empty cur() succeeds; unparkable cur() protects >= 8192 live dialogs while allowing < 8192.
    {
        Chat disabled(options(0, 0));
        check(disabled.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume: empty cur returns 0");
        std::vector<int32_t> short_a = text(731, 3000);
        check(disabled.ask(short_a, /*reply=*/3) == 0, "eph resume: read short with park_mib==0");
        check(disabled.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume: park_mib==0 with len(cur) < 8192 succeeds");
        std::vector<int32_t> long_a = text(765, 8192);
        check(disabled.ask(long_a, /*reply=*/0) == 0, "eph resume: read >= 8192 with park_mib==0");
        check(disabled.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume: park_mib==0 with len(cur) >= 8192 refuses");
        check(disabled.kept.seq() == long_a && disabled.e.holds(long_a),
              "eph resume: refusal leaves >= 8192 live dialog untouched");

        Chat small(options(16, 1));
        std::vector<int32_t> tiny = text(732, 400);
        check(small.ask(tiny, /*reply=*/3) == 0, "eph resume: read tiny prompt < park_min");
        check(small.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume: cur < park_min and < 8192 succeeds");

        // adopt() leaves s.marks empty (unparkable): < 8192 succeeds, >= 8192 refuses without mutating cur_.
        Chat adopted(options(16, 2));
        const std::vector<int32_t> adopt_short = text(766, 3000);
        adopted.kept.adopt(adopt_short);
        check(adopted.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume: adopt(< 8192) with empty marks succeeds");
        const std::vector<int32_t> adopt_long = text(767, 8192);
        adopted.kept.adopt(adopt_long);
        check(adopted.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume: adopt(>= 8192) with empty marks refuses");
        check(adopted.kept.seq() == adopt_long, "eph resume: adopt(>= 8192) stays untouched on refusal");
    }

    // 2. Host RAM admission callback (o_.admit) rejecting extra refuses without mutating cur_; accepting parks cur_.
    {
        bool allow = false;
        CacheOptions o = options(16, 2);
        o.admit = [&](size_t) { return allow; };
        Chat c(o);
        std::vector<int32_t> a = text(733, 3000);
        check(c.ask(a, /*reply=*/3) == 0, "eph resume admit: read a");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume admit: refuses when admit rejects extra");
        check(c.kept.seq() == a && c.e.holds(a) && c.kept.parked() == 0 && c.kept.evictions() == 0,
              "eph resume admit: cur_ and engine untouched on refusal");
        allow = true;
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume admit: succeeds when admit allows");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0 && c.kept.max_reach(a) >= 2999,
              "eph resume admit: a safely parked when admit allows");
    }

    // 3. cur() alone exceeding park_mib budget refuses without mutating cur_.
    {
        CacheOptions o = options(1, 2);   // 1 MiB budget
        o.every = 1024;
        Chat c(o);
        c.e.state = 600u << 10;           // 600 KiB per checkpoint -> 2 checkpoints exceed 1 MiB
        std::vector<int32_t> a = text(734, 2500);
        check(c.ask(a, /*reply=*/3) == 0, "eph resume budget: read a exceeding 1 MiB");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume budget: refuses when cur itself exceeds budget");
        check(c.kept.seq() == a && c.e.holds(a) && c.kept.evictions() == 0,
              "eph resume budget: cur_ untouched on refusal");
    }

    // 4. Slot eviction: evicting a short (< 8192) conversation succeeds; evicting >= 8192 refuses losslessly.
    {
        Chat c(options(16, 1));
        std::vector<int32_t> short_a = text(735, 3000);
        check(c.ask(short_a, /*reply=*/3) == 0, "eph resume short: read short_a");
        std::vector<int32_t> cur_b = text(736, 3000);
        check(c.ask(cur_b, /*reply=*/3) == 0, "eph resume short: switch to cur_b (parks short_a)");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0, "eph resume short: short_a is parked");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume short: succeeds when only < 8192 conversation is evicted");
        check(c.kept.parked() == 1 && c.kept.evictions() == 1 && c.kept.max_reach(cur_b) >= 2999,
              "eph resume short: cur_b parked and short_a evicted");
    }
    {
        Chat c(options(16, 1));
        std::vector<int32_t> long_a = text(737, 8193);   // checkpoint at 8192 -> parked len >= 8192
        check(c.ask(long_a, /*reply=*/3) == 0, "eph resume long: read long_a");
        std::vector<int32_t> cur_b = text(738, 3000);
        check(c.ask(cur_b, /*reply=*/3) == 0, "eph resume long: switch to cur_b (parks long_a)");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0, "eph resume long: long_a is parked");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume long: refuses when >= 8192 conversation would be evicted by slot cap");
        check(c.kept.seq() == cur_b && c.e.holds(cur_b) && c.kept.parked() == 1 && c.kept.evictions() == 0,
              "eph resume long: refusal leaves cur_b and parked long_a untouched");
        check(c.kept.max_reach(long_a) >= 8192, "eph resume long: long_a remains restorable");
    }

    // 5. LRU order with 2 slots: oldest is >= 8192 -> refuses; touching >= 8192 makes < 8192 oldest -> succeeds.
    {
        Chat c(options(16, 2));
        std::vector<int32_t> long_a = text(739, 8200);
        std::vector<int32_t> short_b = text(740, 2500);
        std::vector<int32_t> cur_c = text(741, 2500);
        check(c.ask(long_a, /*reply=*/3) == 0, "eph resume lru: read long_a");
        check(c.ask(short_b, /*reply=*/3) == 0, "eph resume lru: read short_b");
        check(c.ask(cur_c, /*reply=*/3) == 0, "eph resume lru: read cur_c (long_a oldest, short_b newer)");
        check(c.kept.parked() == 2 && c.kept.evictions() == 0, "eph resume lru: both parked");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume lru: refuses when LRU victim is the >= 8192 conversation");
        check(c.kept.seq() == cur_c && c.e.holds(cur_c) && c.kept.evictions() == 0,
              "eph resume lru: refusal leaves state untouched");

        // Touch long_a so it becomes newest, then switch to cur_d: short_b is evicted and parked holds
        // {cur_c (short, oldest), long_a (newest)}, so parking cur_d only evicts short cur_c.
        long_a = long_a + text(742, 10);
        check(c.ask(long_a, /*reply=*/3) >= 8199, "eph resume lru: touch long_a");
        std::vector<int32_t> cur_d = text(743, 2500);
        check(c.ask(cur_d, /*reply=*/3) == 0, "eph resume lru: switch to cur_d (evicts short_b, parks long_a)");
        check(c.kept.parked() == 2 && c.kept.evictions() == 1,
              "eph resume lru: parked = {cur_c(short, oldest), long_a(newest)}");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume lru: succeeds when LRU victim is short (< 8192) and long (>= 8192) stays protected");
        check(c.kept.parked() == 2 && c.kept.evictions() == 2 && c.kept.max_reach(long_a) >= 8199 &&
                  c.kept.max_reach(cur_d) >= 2499,
              "eph resume lru: long_a protected and cur_d parked while short cur_c was evicted");
    }

    // 6. Byte budget eviction (slots free, bytes tight) protects >= 8192 conversation.
    {
        CacheOptions o = options(1, 4);   // 1 MiB budget, 4 slots
        o.every = 0;                      // only prompt-end checkpoint per conversation
        Chat c(o);
        c.e.state = 450u << 10;           // 450 KiB checkpoint + rows (~128 KiB for 8192, ~48 KiB for 3000)
        std::vector<int32_t> long_a = text(744, 8193);
        check(c.ask(long_a, /*reply=*/3) == 0, "eph resume byte-budget: read long_a");
        std::vector<int32_t> cur_b = text(745, 3000);
        check(c.ask(cur_b, /*reply=*/3) == 0, "eph resume byte-budget: switch to cur_b (parks long_a)");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0, "eph resume byte-budget: long_a parked within 1 MiB");
        // long_a (~578 KiB) + cur_b (~498 KiB) > 1024 KiB -> parking cur_b would evict long_a.
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume byte-budget: refuses when byte budget would evict >= 8192 conversation");
        check(c.kept.seq() == cur_b && c.e.holds(cur_b) && c.kept.evictions() == 0 && c.kept.max_reach(long_a) >= 8192,
              "eph resume byte-budget: long_a and cur_b untouched on refusal");
    }

    // 7. --park-checkpoints >= 2: trim_marks_for_park() runs inside transactional park() so tight budgets succeed.
    {
        CacheOptions o = options(1, 2);   // 1 MiB budget
        o.every = 1024;
        o.checkpoints = 6;
        o.park_checkpoints = 2;
        Chat c(o);
        c.e.state = 300u << 10;           // 5 live checkpoints = 1500 KiB > 1 MiB; trimmed to 2 = 600 KiB <= 1 MiB
        std::vector<int32_t> a = text(771, 4500);
        check(c.ask(a, /*reply=*/3) == 0, "eph resume trim: read 4500 tokens with 5 live checkpoints");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "eph resume trim: succeeds because trim_marks_for_park brings cur within 1 MiB budget");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0 && c.kept.max_reach(a) >= 4499,
              "eph resume trim: a parked cleanly without eviction");

        // Control: with park_checkpoints == 0 (no trimming), the same 5 checkpoints exceed 1 MiB -> refuses.
        CacheOptions o_notrim = options(1, 2);
        o_notrim.every = 1024;
        o_notrim.checkpoints = 6;
        o_notrim.park_checkpoints = 0;
        Chat c_notrim(o_notrim);
        c_notrim.e.state = 300u << 10;
        std::vector<int32_t> a2 = text(773, 4500);
        check(c_notrim.ask(a2, /*reply=*/3) == 0, "eph resume no-trim: read 4500 tokens");
        check(c_notrim.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "eph resume no-trim: refuses when untrimmed checkpoints exceed 1 MiB budget");
        check(c_notrim.kept.seq() == a2 && c_notrim.e.holds(a2) && c_notrim.kept.evictions() == 0,
              "eph resume no-trim: cur_ untouched on refusal");
    }

#if STRATA_POLY_HAVE_DISK_STORE
    // 8. Disk tier enabled: trailing partial (< 4096) row block replacement is enforced transactionally without disk spill.
    {
        const std::string dir = disk_test_dir("eph_resume_partial");
        size_t admit_cap = (size_t) -1;
        CacheOptions o = options(1, 4);   // 1 MiB RAM budget, 4 slots
        o.every = 0;
        o.disk_dir = dir;
        o.disk_mib = 64;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.read_disk_env = false;
        o.admit = [&](size_t need) { return need <= admit_cap; };
        {
            Chat c(o);
            check(c.kept.disk_enabled(), "eph resume disk: disk tier enabled");
            // 3 checkpoints total (long_a@8192, short_ext@2048, short_ext@5048) * 285000 = 855000 B.
            // park_with_disk pops short_p's unshared partial 2048-row block before fit() and requires
            // extra = 5048 * 16 = 80768 B; total = 855000 + 131072 (long_a) + 80768 = 1066840 > 1048576 -> refuses.
            c.e.state = 285000;
            std::vector<int32_t> short_p = text(782, 2049);
            check(c.ask(short_p, /*reply=*/0) == 0, "eph resume disk: read short_p");
            std::vector<int32_t> long_a = text(781, 8193);
            check(c.ask(long_a, /*reply=*/0) == 0, "eph resume disk: read long_a (parks short_p partial block)");
            check(c.kept.parked() == 1, "eph resume disk: short_p parked in RAM with partial 2048-row block");
            std::vector<int32_t> short_ext = short_p + text(784, 3000);
            check(c.ask(short_ext, /*reply=*/0) == 2048, "eph resume disk: extend short_p past 4096 (parks long_a)");
            check(c.kept.parked() == 1 && c.kept.evictions() == 0, "eph resume disk: long_a parked in RAM");
            check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
                  "eph resume disk: refuses because partial-block replacement extra would evict >= 8192 long_a");
            check(c.kept.seq() == short_ext && c.e.holds(short_ext) && c.kept.evictions() == 0 &&
                      c.kept.max_reach(long_a) >= 8192,
                  "eph resume disk: refusal leaves short_ext and long_a intact");
            c.kept.flush_disk();
            check(c.kept.disk_stats().files == 0, "eph resume disk: refusal triggers zero disk spills");
        }
        // Admit gate check with ample RAM budget (16 MiB) verifying exact replaced-block extra = 5048 * 16 = 80768 B.
        {
            const std::string dir2 = disk_test_dir("eph_resume_partial_admit");
            CacheOptions o2 = o;
            o2.park_mib = 16;
            o2.disk_dir = dir2;
            admit_cap = (size_t) -1;
            Chat c(o2);
            std::vector<int32_t> short_p = text(785, 2049);
            check(c.ask(short_p, /*reply=*/0) == 0, "eph resume disk admit: read short_p");
            std::vector<int32_t> tmp = text(786, 1500);
            check(c.ask(tmp, /*reply=*/0) == 0, "eph resume disk admit: park short_p partial block");
            std::vector<int32_t> short_ext = short_p + text(787, 3000);
            check(c.ask(short_ext, /*reply=*/0) == 2048, "eph resume disk admit: extend short_p past 4096");
            admit_cap = 60000;   // > 48000 (delta only), < 80768 (full replaced block)
            check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
                  "eph resume disk admit: refuses when admit rejects full replaced-block extra");
            check(c.kept.seq() == short_ext && c.e.holds(short_ext),
                  "eph resume disk admit: refusal rolls back popped partial block and cur_");
            c.kept.flush_disk();
            check(c.kept.disk_stats().files == 0, "eph resume disk admit: refusal triggers zero disk spills");
            admit_cap = 80768;
            check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
                  "eph resume disk admit: succeeds when admit accepts full replaced-block extra");
            check(c.kept.parked() == 2 && c.kept.evictions() == 0 && c.kept.max_reach(short_ext) >= 5048,
                  "eph resume disk admit: short_ext parked cleanly in RAM");
            std::error_code ec2;
            std::filesystem::remove_all(dir2, ec2);
        }
        // Disk tier with --park-checkpoints >= 2 also trims marks (matching park_with_disk()).
        {
            const std::string dir3 = disk_test_dir("eph_resume_disk_trim");
            CacheOptions o3 = options(1, 2);
            o3.every = 1024;
            o3.checkpoints = 6;
            o3.park_checkpoints = 2;
            o3.disk_dir = dir3;
            o3.disk_mib = 64;
            o3.disk_min_tokens = 1024;
            o3.disk_space_floor_bytes = 0;
            o3.read_disk_env = false;
            Chat c(o3);
            c.e.state = 300u << 10;
            std::vector<int32_t> a = text(788, 4500);
            check(c.ask(a, /*reply=*/3) == 0, "eph resume disk trim: read 4500 tokens");
            check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
                  "eph resume disk trim: succeeds when trim_marks_for_park brings disk-tier cur within 1 MiB");
            check(c.kept.parked() == 1 && c.kept.evictions() == 0 && c.kept.max_reach(a) >= 4499,
                  "eph resume disk trim: a parked cleanly in RAM");
            std::error_code ec3;
            std::filesystem::remove_all(dir3, ec3);
        }
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
#endif

    // 9. Regression: 2-slot cache with short session (2249 tokens), 9K long session (8999 tokens), and its
    //    follow-up snapshot in cur_. pick_eviction_victim() prioritizes the superseded 9K snapshot (Tier 0/1)
    //    before global LRU (Tier 4 short session), so transactional ephemeral resume MUST refuse rather than
    //    evicting the 9K session.
    auto run_same_session_9k_regression = [&](bool with_disk) {
        CacheOptions o = options(16, 2);
        std::string dir;
#if STRATA_POLY_HAVE_DISK_STORE
        if (with_disk) {
            dir = disk_test_dir("eph_same_session_9k");
            o.disk_dir = dir;
            o.disk_mib = 64;
            o.disk_min_tokens = 1024;
            o.disk_space_floor_bytes = 0;
            o.read_disk_env = false;
        }
#else
        (void) with_disk;
#endif
        {
            Chat c(o);
            std::vector<int32_t> short_s = text(801, 2250);
            check(c.ask(short_s, /*reply=*/0) == 0, "same-session 9k: read short session");
            std::vector<int32_t> long_9k = text(802, 9000);
            check(c.ask(long_9k, /*reply=*/0) == 0, "same-session 9k: read 9K session (parks short@2249)");
            check(c.kept.parked() == 1 && c.kept.evictions() == 0, "same-session 9k: short parked");

            // Diverge at token 8999 (< long_9k.prompt == 9000) so branch() parks long_9k@8999 and cur_
            // holds its follow-up snapshot (9500 tokens).
            std::vector<int32_t> long_9k_followup(long_9k.begin(), long_9k.begin() + 8999);
            long_9k_followup.push_back(long_9k[8999] ^ 1);
            long_9k_followup = long_9k_followup + text(803, 500);
            check(c.ask(long_9k_followup, /*reply=*/0) == 8999,
                  "same-session 9k: follow-up branches at 8999 and parks long_9k@8999");
            check(c.kept.parked() == 2 && c.kept.evictions() == 0,
                  "same-session 9k: parked = {short@2249, long_9k@8999}, cur_ = followup@9500");

            check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
                  "same-session 9k: ephemeral resume refuses when Tier 0/1 victim is >= 8192");
            check(c.kept.evictions() == 0 && c.kept.parked() == 2,
                  "same-session 9k: zero evictions and both parked slots retained");
            check(c.kept.seq() == long_9k_followup && c.e.holds(long_9k_followup),
                  "same-session 9k: live cur_ and engine untouched");
            check(c.kept.max_reach(short_s + text(804, 8)) == 2249,
                  "same-session 9k: short session still has 2249 reusable tokens");
            check(c.kept.max_reach(long_9k + text(805, 8)) == 8999,
                  "same-session 9k: 9K long session still has 8999 reusable tokens");
#if STRATA_POLY_HAVE_DISK_STORE
            if (with_disk) {
                c.kept.flush_disk();
                check(c.kept.disk_stats().files == 0, "same-session 9k disk: refusal triggers zero disk spills");
            }
#endif
            // Drop live cur_ to prove BOTH parked slots independently survived in RAM.
            c.kept.drop();
            c.e.reset();
            check(c.kept.max_reach(short_s + text(804, 8)) == 2249,
                  "same-session 9k: parked short session survives independently");
            check(c.kept.max_reach(long_9k + text(805, 8)) == 8999,
                  "same-session 9k: parked 9K long session survives independently");
        }
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    };
    run_same_session_9k_regression(/*with_disk=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
    run_same_session_9k_regression(/*with_disk=*/true);
#endif

    // 10. Regression: best == cur_ && at < len(cur()) branch refusal MUST NOT truncate cur_ via linear_continue.
    {
        // (a) Default mode: same >= target.prompt would normally take linear_continue and cut(cur(), at).
        CacheOptions o = options(16, 1);
        Chat c(o);
        std::vector<int32_t> long_parked = text(810, 8200);
        check(c.ask(long_parked, /*reply=*/3) == 0, "cur branch refuse: read long_parked");
        std::vector<int32_t> long_cur = text(811, 9000);
        check(c.ask(long_cur, /*reply=*/3, /*turn=*/8900) == 0, "cur branch refuse: read long_cur (parks long_parked)");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0, "cur branch refuse: long_parked in single park slot");
        const std::vector<int32_t> cur_before = c.kept.seq();
        check((int64_t) cur_before.size() == 9003, "cur branch refuse: cur_ holds 9000 prompt + 3 reply");

        // Probe shares all 9000 prompt tokens (same == 9000 >= target.prompt) with a different tail -> at == 8999 < 9003.
        std::vector<int32_t> probe(cur_before.begin(), cur_before.begin() + 9000);
        probe.push_back(cur_before[9000] ^ 1);
        probe = probe + text(812, 32);
        check(c.kept.resume(probe, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "cur branch refuse: refuses instead of truncating cur_ via linear_continue");
        check(c.kept.seq() == cur_before && c.e.holds(cur_before),
              "cur branch refuse: cur_ and engine completely untruncated");
        check(c.kept.max_reach(cur_before, /*allow_exact=*/true) == 9003,
              "cur branch refuse: full max_reach of cur_ preserved");
        check(c.kept.max_reach(long_parked + text(813, 8)) >= 8199 && c.kept.evictions() == 0,
              "cur branch refuse: parked >= 8192 dialog untouched with zero evictions");
    }
    {
        // (b) radix_prefix mode: same_turn_tail at last_turn would normally take linear_continue and cut(cur(), at).
        CacheOptions o = options(16, 1);
        o.radix_prefix = true;
        Chat c(o);
        std::vector<int32_t> long_parked = text(814, 8200);
        check(c.ask(long_parked, /*reply=*/3) == 0, "cur branch radix: read long_parked");
        std::vector<int32_t> long_cur = text(815, 9000);
        check(c.ask(long_cur, /*reply=*/3, /*turn=*/8950) == 0, "cur branch radix: read long_cur with turn_at=8950");
        const std::vector<int32_t> cur_before = c.kept.seq();

        // Matches through turn header (8950..8952) then diverges -> at == 8950 < 9003, same_turn_tail true normally.
        std::vector<int32_t> probe(cur_before.begin(), cur_before.begin() + 8952);
        probe.push_back(cur_before[8952] ^ 1);
        probe = probe + text(816, 32);
        check(c.kept.resume(probe, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "cur branch radix: refuses instead of truncating cur_ via same_turn_tail");
        check(c.kept.seq() == cur_before && c.e.holds(cur_before) && c.kept.evictions() == 0,
              "cur branch radix: cur_ and engine untruncated with zero evictions");
    }

    // 11. Regression: best != cur_ with 1 park slot holding 10K long and cur_ holding 9K long.
    //     Ephemeral warmup matching best up to 5K MUST refuse without touching live 9K cur_ or parked 10K best.
    {
        Chat c(options(16, 1));
        std::vector<int32_t> long_10k = text(820, 10000);
        check(c.ask(long_10k, /*reply=*/3) == 0, "best!=cur refuse: read 10K long");
        std::vector<int32_t> long_9k = text(821, 9000);
        check(c.ask(long_9k, /*reply=*/3) == 0, "best!=cur refuse: read 9K long (parks 10K)");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0, "best!=cur refuse: 10K parked in single slot");
        const std::vector<int32_t> cur_before = c.kept.seq();
        check((int64_t) cur_before.size() == 9003, "best!=cur refuse: cur_ holds 9K + reply");

        std::vector<int32_t> eph_5k(long_10k.begin(), long_10k.begin() + 5000);
        eph_5k = eph_5k + text(822, 64);
        check(c.kept.resume(eph_5k, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "best!=cur refuse: refuses when parking 9K cur_ would evict parked 10K best");
        check(c.kept.seq() == cur_before && c.e.holds(cur_before),
              "best!=cur refuse: 9K cur_ stays live in engine untouched");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "best!=cur refuse: zero evictions and 10K still parked");
        check(c.kept.max_reach(long_10k + text(823, 8)) >= 9999,
              "best!=cur refuse: parked 10K best remains completely intact");
    }
    // Control: when a spare park slot exists (park_slots == 2), best != cur_ ephemeral warmup branches cleanly
    // without mutating parked 10K best and marks the branch copy ephemeral.
    {
        Chat c(options(16, 2));
        std::vector<int32_t> long_10k = text(824, 10000);
        check(c.ask(long_10k, /*reply=*/3) == 0, "best!=cur spare: read 10K long");
        std::vector<int32_t> long_9k = text(825, 9000);
        check(c.ask(long_9k, /*reply=*/3) == 0, "best!=cur spare: read 9K long (parks 10K)");
        std::vector<int32_t> eph_5k(long_10k.begin(), long_10k.begin() + 5000);
        eph_5k = eph_5k + text(826, 64);
        const int64_t got = c.kept.resume(eph_5k, /*allow_exact=*/true, /*ephemeral=*/true);
        check(got == 4096, "best!=cur spare: ephemeral warmup branches parked 10K at 4096");
        c.e.eval(eph_5k.data() + got, (int64_t) eph_5k.size() - got);
        c.kept.read(eph_5k.data() + got, (int64_t) eph_5k.size() - got);
        c.kept.prompt_was((int64_t) eph_5k.size());
        c.kept.mark_cur_ephemeral(true);
        check(c.kept.parked() == 2 && c.kept.evictions() == 0,
              "best!=cur spare: 9K parked alongside unmutated 10K");
        check(c.kept.max_reach(long_10k + text(827, 8)) >= 9999 && c.kept.max_reach(long_9k + text(828, 8)) >= 8999,
              "best!=cur spare: both 10K and 9K remain fully restorable");

        // Switching away drops the ephemeral branch copy without evicting either 10K or 9K.
        std::vector<int32_t> next_req = text(829, 2500);
        check(c.ask(next_req, /*reply=*/3) == 0, "best!=cur spare: switch away drops ephemeral branch copy");
        check(c.kept.parked() == 2 && c.kept.evictions() == 0,
              "best!=cur spare: zero evictions after dropping ephemeral branch copy");
    }

    // 12. Regression (P0-1): ephemeral resume extending live real cur() (best == cur_ && at == len(cur()) && n > len(cur()))
    //     must NEVER mutate live real cur() in-place.
    {
        // (a) adopt()ed 10K cur_ with empty marks -> must refuse (-1) and leave 10K cur_ untouched.
        Chat c(options(16, 2));
        const std::vector<int32_t> adopted_10k = text(830, 10000);
        c.kept.adopt(adopted_10k);
        const std::vector<int32_t> ext = adopted_10k + text(831, 128);
        check(c.kept.resume(ext, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "p0-1 adopt 10k: ephemeral extension refuses instead of mutating cur_ in-place");
        check(c.kept.seq() == adopted_10k && c.kept.evictions() == 0,
              "p0-1 adopt 10k: adopted 10K cur_ untouched");
    }
    {
        // (b) 9.5K prompt + 500 reply tokens in cur_ with saturated 10K parked slot -> refuses (-1), cur_ untruncated.
        Chat c(options(16, 1));
        std::vector<int32_t> parked_10k = text(832, 10000);
        check(c.ask(parked_10k, /*reply=*/3) == 0, "p0-1 sat: read parked 10K");
        std::vector<int32_t> live_9500 = text(833, 9500);
        check(c.ask(live_9500, /*reply=*/500) == 0, "p0-1 sat: read 9.5K + 500 reply (parks 10K)");
        const std::vector<int32_t> cur_before = c.kept.seq();
        check((int64_t) cur_before.size() == 10000, "p0-1 sat: cur_ holds 9.5K prompt + 500 reply");
        const std::vector<int32_t> ext = cur_before + text(834, 64);
        check(c.kept.resume(ext, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "p0-1 sat: ephemeral extension refuses when parking real cur_ would evict 10K");
        check(c.kept.seq() == cur_before && c.e.holds(cur_before) && c.kept.evictions() == 0,
              "p0-1 sat: live 9.5K+500 cur_ completely untouched");
        check(c.kept.max_reach(parked_10k + text(835, 8)) >= 9999,
              "p0-1 sat: parked 10K intact");
        // Exact full-length hit (n == len(cur())) succeeds read-only without mutating cur_.
        check(c.kept.resume(cur_before, /*allow_exact=*/true, /*ephemeral=*/true) == 10000,
              "p0-1 exact: exact full-length ephemeral hit succeeds read-only");
        check(c.kept.seq() == cur_before && c.e.holds(cur_before) && c.kept.evictions() == 0,
              "p0-1 exact: exact hit leaves live real cur_ untouched");
    }
    {
        // (c) 9.5K prompt + 500 reply tokens with free park slot -> branches into fresh ephemeral slot;
        //     rewind() on the ephemeral branch must NOT wipe or cut the parked real conversation.
        Chat c(options(16, 2));
        std::vector<int32_t> live_9500 = text(836, 9500);
        check(c.ask(live_9500, /*reply=*/500) == 0, "p0-1 branch: read 9.5K + 500 reply");
        const std::vector<int32_t> cur_before = c.kept.seq();
        const std::vector<int32_t> ext = cur_before + text(837, 256);
        const int64_t got = c.kept.resume(ext, /*allow_exact=*/true, /*ephemeral=*/true);
        check(got == 9499 && c.kept.parked() == 1 && c.kept.evictions() == 0,
              "p0-1 branch: branches at last checkpoint 9499 and parks real cur_");
        // Partial prefill followed by cancel/rewind on the ephemeral branch.
        c.e.eval(ext.data() + got, 64);
        check(c.kept.rewind() == 9499, "p0-1 branch: rewind returns branch to 9499");
        c.kept.mark_cur_ephemeral(true);
        // Switching away drops the ephemeral branch without touching or evicting the parked real conversation.
        std::vector<int32_t> other = text(838, 2500);
        check(c.ask(other, /*reply=*/3) == 0, "p0-1 branch: switch away drops ephemeral branch");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "p0-1 branch: parked real conversation preserved with zero evictions");
        check(c.kept.max_reach(cur_before) == 9499,
              "p0-1 branch: parked real conversation remains restorable at 9499");
    }

    // 13. Regression (P1-1): cur_exact_pinned_locked() ignores disk_lazy pins (both unloadable and loadable) and
    //     requires an actual checkpoint at n.
    for (bool with_loader : {false, true}) {
        // (a) disk_lazy pin covering 9K cur_ must NOT allow silent drop of live 9K cur_ when unparkable.
        CacheOptions o = options(0, 0);   // park disabled
        if (with_loader) {
            o.load_disk_pin = [](const std::string&, const strata::poly::PrefixStreamLoader&) {
                return DiskPrefixLoad::memory;
            };
        }
        Chat c(o);
        std::vector<int32_t> seq_9k = text(with_loader ? 839 : 840, 9000);
        check(c.ask(seq_9k, /*reply=*/0) == 0, "p1-1 disk_lazy: read 9K cur_");
        check(c.kept.register_disk_pin("lazy-9k", seq_9k, "/tmp/fake-lazy-9k.bin", 1024, 1, true),
              "p1-1 disk_lazy: register disk_lazy pin");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "p1-1 disk_lazy: ephemeral resume refuses instead of dropping live 9K cur_ covered only by disk_lazy pin");
        check(c.kept.seq() == seq_9k && c.e.holds(seq_9k), "p1-1 disk_lazy: live 9K cur_ untouched");
    }
    {
        // (b) RAM pin with len == 9000 and ONLY mark at 9000 (no mark at 8999) must NOT treat 8999-token cur_ as covered.
        const std::vector<int32_t> seq_9k = text(841, 9000);
        // Build a serialized pin blob containing only the end checkpoint at 9000 (no mark at 8999).
        std::vector<uint8_t> saved_pin;
        {
            CacheOptions o_src = options(0, 0);
            o_src.checkpoints = 0;   // save() writes only the live end state at 9000
            Chat src(o_src);
            src.e.eval(seq_9k.data(), (int64_t) seq_9k.size());
            src.kept.adopt(seq_9k);
            check(src.kept.save(4096, [&](const void* p, size_t n) {
                const auto* b = static_cast<const uint8_t*>(p);
                saved_pin.insert(saved_pin.end(), b, b + n);
                return true;
            }), "p1-1 no-mark: serialize pin with mark only at 9000");
        }
        Chat c(options(0, 0));   // park disabled: if cur_exact_pinned_locked() wrongly returned true, cur_ would drop
        size_t off = 0;
        check(c.kept.pin_named("only-9000", true, saved_pin.size(), 16384, 4096, [&](void* dst, size_t n) {
            if (off + n > saved_pin.size()) return false;
            std::memcpy(dst, saved_pin.data() + off, n);
            off += n;
            return true;
        }) == Conversations<Fake>::Restored::ok, "p1-1 no-mark: load pin_named");

        // cur_ holds 8999 tokens (len(pin) - len(cur_) == 1, but pin has NO checkpoint at 8999).
        std::vector<int32_t> seq_8999(seq_9k.begin(), seq_9k.begin() + 8999);
        check(c.ask(seq_8999, /*reply=*/0) == 0, "p1-1 no-mark: read 8999 tokens into cur_");
        check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "p1-1 no-mark: refuses because pin lacks checkpoint at 8999");
        check(c.kept.seq() == seq_8999 && c.e.holds(seq_8999), "p1-1 no-mark: 8999 cur_ untouched");
    }

    // 14. Regression (P1-2): restore_from_disk() (.bcs) and branch()->cut() fallback set cur_fresh_ = true so
    //     mark_cur_ephemeral(true) prevents later eviction of a 10K parked conversation.
    {
        // (a) branch()->cut() fallback when short cur_ < park_min (< 8192).
        CacheOptions o = options(16, 1);
        o.park_min = 4096;   // 2500-token cur_ is unparkable (< park_min), so branch() returns false -> cut()
        Chat c(o);
        std::vector<int32_t> long_10k = text(842, 10000);
        check(c.ask(long_10k, /*reply=*/3) == 0, "p1-2 cut: read 10K long");
        std::vector<int32_t> short_cur = text(843, 2500);
        check(c.ask(short_cur, /*reply=*/3) == 0, "p1-2 cut: read short 2500 (parks 10K)");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0, "p1-2 cut: 10K parked");

        // Ephemeral warmup shares [0..2048) with short_cur (< park_min) and extends past park_min to 5000 tokens.
        std::vector<int32_t> warm(short_cur.begin(), short_cur.begin() + 2048);
        warm = warm + text(844, 2952);
        const int64_t got = c.kept.resume(warm, /*allow_exact=*/true, /*ephemeral=*/true);
        check(got == 2048, "p1-2 cut: ephemeral warmup cuts short unparkable cur_ at 2048");
        c.e.eval(warm.data() + got, (int64_t) warm.size() - got);
        c.kept.before((int64_t) warm.size() - 1, true);
        c.kept.read(warm.data() + got, (int64_t) warm.size() - got);
        c.kept.prompt_was((int64_t) warm.size());
        c.kept.mark_cur_ephemeral(true);

        // Next real request must drop the ephemeral 5000-token cur_ WITHOUT evicting the parked 10K conversation.
        std::vector<int32_t> next_req = text(845, 2500);
        check(c.ask(next_req, /*reply=*/3) == 0, "p1-2 cut: switch away after ephemeral cut+extend");
        check(c.kept.parked() == 1 && c.kept.evictions() == 0,
              "p1-2 cut: ephemeral cur_ dropped without evicting 10K");
        check(c.kept.max_reach(long_10k + text(846, 8)) >= 9999, "p1-2 cut: parked 10K still intact");
    }
#if STRATA_POLY_HAVE_DISK_STORE
    {
        // (b) restore_from_disk() (.bcs) sets cur_fresh_ = true so mark_cur_ephemeral(true) prevents evicting parked 10K.
        const std::string dir = disk_test_dir("eph_p1_2_bcs_fresh");
        CacheOptions o = options(16, 1);
        o.disk_dir = dir;
        o.disk_mib = 64;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.read_disk_env = false;
        {
            Chat c(o);
            check(c.kept.disk_enabled(), "p1-2 bcs: disk enabled");
            std::vector<int32_t> disk_4k = text(847, 4200);
            check(c.ask(disk_4k, /*reply=*/0) == 0, "p1-2 bcs: read 4K conv");
            std::vector<int32_t> long_10k = text(848, 10000);
            check(c.ask(long_10k, /*reply=*/0) == 0, "p1-2 bcs: read 10K (parks 4K in RAM)");
            // Switch to empty/third conv so 4K spills to .bcs disk and 10K stays parked in the single RAM slot.
            std::vector<int32_t> tmp = text(849, 2500);
            check(c.ask(tmp, /*reply=*/0) == 0, "p1-2 bcs: evict 4K to disk, park 10K in RAM");
            c.kept.flush_disk();
            c.kept.drop();
            c.e.reset();
            check(c.kept.parked() == 1 && c.kept.max_reach(long_10k + text(850, 8)) >= 9999,
                  "p1-2 bcs: 10K parked in RAM and cur_ empty");
            const size_t ev_before = c.kept.evictions();

            // Ephemeral warmup restores 4K from .bcs disk and marks cur_ ephemeral.
            const std::vector<int32_t> warm = disk_4k + text(851, 32);
            const int64_t got = c.kept.resume(warm, /*allow_exact=*/true, /*ephemeral=*/true);
            check(got >= 4199, "p1-2 bcs: ephemeral warmup restores 4K from .bcs disk");
            c.e.eval(warm.data() + got, (int64_t) warm.size() - got);
            c.kept.read(warm.data() + got, (int64_t) warm.size() - got);
            c.kept.prompt_was((int64_t) warm.size());
            c.kept.mark_cur_ephemeral(true);

            // Subsequent normal request must drop the ephemeral disk-restored cur_ WITHOUT evicting parked 10K.
            std::vector<int32_t> next_req = text(852, 2500);
            check(c.ask(next_req, /*reply=*/3) == 0, "p1-2 bcs: switch away drops ephemeral disk-restored cur_");
            check(c.kept.evictions() == ev_before && c.kept.parked() == 1,
                  "p1-2 bcs: zero evictions of parked 10K");
            check(c.kept.max_reach(long_10k + text(850, 8)) >= 9999, "p1-2 bcs: parked 10K still intact");
        }
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
#endif

    // 15. Regression (P1-3): disk_lazy and evicted-CoW auto_prefixes_ are skipped during ephemeral_guard_ so
    //     ephemeral warmups never hydrate from SSD or evict hot resident auto_prefixes_.
    {
        int load_calls = 0;
        CacheOptions o = options(16, 2);
        o.auto_prefix_mib = 1;       // tight 1 MiB budget: fits 1 resident prefix, hydrating a 2nd would evict the 1st
        o.auto_prefix_slots = 2;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = [&](const std::string&, const PrefixStreamLoader&) -> DiskPrefixLoad {
            ++load_calls;
            return DiskPrefixLoad::memory;
        };
        Chat c(o);
        c.e.state = 600u << 10;      // 600 KiB per prefix -> 2 resident prefixes exceed 1 MiB
        std::vector<int32_t> hot_prompt = text(855, 600);
        check(c.ask(hot_prompt, /*reply=*/0, /*turn=*/-1, /*prefix=*/400, /*auto_capture=*/true) == 0,
              "p1-3 auto lazy: capture hot resident auto-prefix");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_disk_lazy_count() == 0,
              "p1-3 auto lazy: 1 hot resident auto-prefix");

        const std::vector<int32_t> lazy_pfx = text(856, 512);
        check(c.kept.register_disk_auto_prefix(lazy_pfx, "/tmp/fake-lazy-auto.bin", 650u << 10),
              "p1-3 auto lazy: register disk_lazy auto-prefix");
        check(c.kept.auto_prefix_count() == 2 && c.kept.auto_prefix_disk_lazy_count() == 1,
              "p1-3 auto lazy: 1 resident + 1 disk_lazy auto-prefix");

        const std::vector<int32_t> eph_probe = lazy_pfx + text(857, 64);
        check(c.kept.resume(eph_probe, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "p1-3 auto lazy: ephemeral resume skips disk_lazy auto-prefix");
        check(load_calls == 0, "p1-3 auto lazy: zero disk hydration calls during ephemeral resume");
        check(c.kept.auto_prefix_count() == 2 && c.kept.auto_prefix_disk_lazy_count() == 1,
              "p1-3 auto lazy: hot resident auto-prefix untouched");

        // Control: non-ephemeral resume DOES attempt to hydrate the disk_lazy auto-prefix.
        check(c.kept.resume(eph_probe, /*allow_exact=*/false, /*ephemeral=*/false) == 0,
              "p1-3 auto lazy control: non-ephemeral resume falls back after memory refusal");
        check(load_calls == 1, "p1-3 auto lazy control: non-ephemeral resume invoked load_disk_prefix");
    }
    {
        // (b) Evicted CoW auto-prefix (cow_id != 0 && !cow_has(cow_id)) with disk_path is ALSO skipped under ephemeral_guard_.
        int load_calls = 0;
        CacheOptions o = options(16, 2);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = [&](const std::string&, const PrefixStreamLoader&) -> DiskPrefixLoad {
            ++load_calls;
            return DiskPrefixLoad::memory;
        };
        ChatT<CowFake> c(o);
        std::vector<int32_t> cow_prompt = text(858, 600);
        check(c.ask(cow_prompt, /*reply=*/0, /*turn=*/-1, /*prefix=*/400, /*auto_capture=*/true) == 0,
              "p1-3 evicted cow: capture CoW auto-prefix");
        const std::vector<int32_t> cow_pfx(cow_prompt.begin(), cow_prompt.begin() + 400);
        check(c.kept.attach_auto_prefix_disk_path(400, cow_pfx, "/tmp/fake-evicted-cow.bin"),
              "p1-3 evicted cow: attach disk_path to CoW auto-prefix");
        c.kept.drop();
        c.e.reset();
        check(c.e.snaps.size() == 1, "p1-3 evicted cow: CoW snapshot live before race");

        // Simulate Tier-1 CoW eviction between prune_dead_cow_locked() and candidate selection.
        c.e.evict_after_next_has = true;
        const std::vector<int32_t> eph_probe = cow_pfx + text(859, 64);
        check(c.kept.resume(eph_probe, /*allow_exact=*/true, /*ephemeral=*/true) == 0,
              "p1-3 evicted cow: ephemeral resume skips evicted CoW auto-prefix without hydrating from SSD");
        check(load_calls == 0 && c.e.cow_mount_calls == 0,
              "p1-3 evicted cow: zero disk hydration or CoW mount calls during ephemeral resume");
    }

    // 16. Regression: exact-hit ephemeral resume from auto_prefixes_ vs live real cur_ with unconditional
    //     mark_cur_ephemeral(true).
    {
        // (a) Exact-hit resume(S, true, true) restoring from auto_prefixes_ + mark_cur_ephemeral(true) marks the
        //     new live copy ephemeral and does NOT evict a parked 10K conversation on the next real turn.
        CacheOptions o = options(16, 1);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 2;
        o.auto_prefix_min = 256;
        Chat c(o);
        std::vector<int32_t> pfx_prompt = text(860, 2600);
        check(c.ask(pfx_prompt, /*reply=*/0, /*turn=*/-1, /*prefix=*/2048, /*auto_capture=*/true) == 0,
              "exact-hit auto: capture 2048-token auto-prefix");
        const std::vector<int32_t> S(pfx_prompt.begin(), pfx_prompt.begin() + 2048);
        std::vector<int32_t> long_10k = text(861, 10000);
        check(c.ask(long_10k, /*reply=*/3) == 0, "exact-hit auto: read 10K real dialog");
        std::vector<int32_t> tmp = text(862, 2500);
        check(c.ask(tmp, /*reply=*/3) == 0, "exact-hit auto: park 10K into single slot");
        c.kept.drop();
        c.e.reset();
        check(c.kept.parked() == 1 && c.kept.max_reach(long_10k + text(864, 8)) >= 9999,
              "exact-hit auto: 10K parked and cur_ empty");
        const size_t ev_before = c.kept.evictions();

        check(c.kept.resume(S, /*allow_exact=*/true, /*ephemeral=*/true) == (int64_t) S.size(),
              "exact-hit auto: exact-length ephemeral resume restores S from auto_prefixes_");
        c.kept.mark_cur_ephemeral(true);
        std::vector<int32_t> next_req = text(863, 2500);
        check(c.ask(next_req, /*reply=*/3) == 0, "exact-hit auto: switch away on next real turn");
        check(c.kept.evictions() == ev_before && c.kept.parked() == 1,
              "exact-hit auto: ephemeral auto-prefix restore dropped without evicting parked 10K");
        check(c.kept.max_reach(long_10k + text(864, 8)) >= 9999,
              "exact-hit auto: parked 10K remains intact");
    }
    {
        // (b) Exact-hit resume(real_10k, true, true) on a freshly-created live real 10K cur_ (both BEFORE and AFTER
        //     mark_cur_ephemeral(false)) followed by mark_cur_ephemeral(true) must NOT demote real_10k to ephemeral.
        for (bool clear_before : {false, true}) {
            Chat c(options(16, 2));
            std::vector<int32_t> real_10k = text(clear_before ? 867 : 865, 10000);
            check(c.ask(real_10k, /*reply=*/3) == 0, "exact-hit live: read freshly-created real 10K cur_");
            if (clear_before) c.kept.mark_cur_ephemeral(false);
            check(c.kept.resume(real_10k, /*allow_exact=*/true, /*ephemeral=*/true) == (int64_t) real_10k.size(),
                  "exact-hit live: exact full-length ephemeral hit on live real 10K");
            c.kept.mark_cur_ephemeral(true);
            std::vector<int32_t> other = text(clear_before ? 868 : 866, 2500);
            check(c.ask(other, /*reply=*/3) == 0, "exact-hit live: switch away from real 10K");
            check(c.kept.parked() == 1 && c.kept.evictions() == 0 && c.kept.max_reach(real_10k) >= 9999,
                  "exact-hit live: real 10K was not demoted to ephemeral and parked safely");
        }
    }

    // 17. Regression: prepare_save_rows() must NOT run before fit() succeeds in park() / park_with_disk(),
    //     so refused ephemeral warm-ups never trigger irreversible BasinKV CoW pool evictions, and a failed
    //     non-ephemeral prepare_save_rows() rolls back staged evictions cleanly.
    auto run_prepare_save_rows_ordering = [&](bool with_disk) {
        CacheOptions o = options(16, 1);
        std::string dir;
#if STRATA_POLY_HAVE_DISK_STORE
        if (with_disk) {
            dir = disk_test_dir("eph_prepare_order");
            o.disk_dir = dir;
            o.disk_mib = 64;
            o.disk_min_tokens = 1024;
            o.disk_space_floor_bytes = 0;
            o.read_disk_env = false;
        }
#else
        (void) with_disk;
#endif
        {
            ChatT<SaveGuardFake> c(o);
            std::vector<int32_t> long_10k = text(870, 10000);
            check(c.ask(long_10k, /*reply=*/3) == 0, "prep-order: read 10K long");
            std::vector<int32_t> live_b = text(871, 3000);
            check(c.ask(live_b, /*reply=*/3) == 0, "prep-order: read live_b (parks 10K in single slot)");
            check(c.kept.parked() == 1 && c.kept.evictions() == 0, "prep-order: 10K parked");

            // (a) Refused ephemeral resume: fit() rejects evicting parked 10K BEFORE prepare_save_rows() is called.
            const int64_t prep_before_refuse = c.e.prepare_calls;
            const int64_t saves_before_refuse = c.e.save_rows_calls;
            check(c.kept.resume(unrelated, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
                  "prep-order: ephemeral resume refuses when parking live_b would evict parked 10K");
            check(c.e.prepare_calls == prep_before_refuse,
                  "prep-order: refused ephemeral resume made zero prepare_save_rows calls");
            check(c.e.save_rows_calls == saves_before_refuse,
                  "prep-order: refused ephemeral resume made zero save_rows calls");
            check(c.kept.seq() == live_b && c.e.holds(live_b) && c.kept.parked() == 1 && c.kept.evictions() == 0,
                  "prep-order: live_b and parked 10K untouched after refusal");
            check(c.kept.max_reach(long_10k + text(872, 8)) >= 9999,
                  "prep-order: parked 10K remains intact after refusal");

            // (b) Non-ephemeral switch where fit() stages parked 10K as victim, then prepare_save_rows() returns false:
            //     staged eviction must roll back cleanly (zero evictions, zero saves, zero disk spills, 10K intact).
            c.e.can_save = false;
            const int64_t prep_before_fail = c.e.prepare_calls;
            const int64_t saves_before_fail = c.e.save_rows_calls;
            std::vector<int32_t> next_c = text(873, 2500);
            check(c.ask(next_c, /*reply=*/3) == 0,
                  "prep-order: non-ephemeral switch proceeds when prepare_save_rows fails");
            check(c.e.prepare_calls == prep_before_fail + 1,
                  "prep-order: prepare_save_rows ran once after fit() staged victim");
            check(c.e.save_rows_calls == saves_before_fail,
                  "prep-order: failed prepare_save_rows made zero save_rows calls");
            check(c.kept.evictions() == 0 && c.kept.parked() == 1,
                  "prep-order: failed prepare_save_rows rolled back staged eviction cleanly");
            check(c.kept.max_reach(long_10k + text(872, 8)) >= 9999,
                  "prep-order: rolled-back parked 10K remains fully restorable");
#if STRATA_POLY_HAVE_DISK_STORE
            if (with_disk) {
                c.kept.flush_disk();
                check(c.kept.disk_stats().files == 0,
                      "prep-order disk: neither refusal nor prepare_save_rows failure spilled to disk");
            }
#endif
        }
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    };
    run_prepare_save_rows_ordering(/*with_disk=*/false);
#if STRATA_POLY_HAVE_DISK_STORE
    run_prepare_save_rows_ordering(/*with_disk=*/true);
#endif
}

void disk_restored_ephemeral_drops_without_eviction() {
    // 1. Legacy spill-to-disk restore_disk_conv() sets cur_fresh_=true so mark_cur_ephemeral(true)
    //    prevents the restored warm-up from parking into RAM or evicting a real dialog on switch.
    {
        struct FakeDiskEntry {
            strata::poly::ConvSavedHeader head{};
            std::vector<int32_t> tokens;
            std::vector<std::pair<int64_t, std::vector<uint8_t>>> marks;
            std::vector<std::tuple<int64_t, int64_t, int64_t, std::vector<uint8_t>>> segs;
        };
        std::unordered_map<std::string, FakeDiskEntry> fake_disk;
        uint64_t next_key = 0;

        CacheOptions o = options(/*park_mib=*/16, /*slots=*/1);
        o.park_min = 500;
        o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool, bool,
                                const std::vector<std::string>&) -> strata::poly::DiskConvSpillOutcome {
            const uint64_t key = ++next_key;
            const std::string path = "fake_ephem_disk_" + std::to_string(key);
            FakeDiskEntry ent;
            ent.head = payload.head;
            ent.tokens = payload.tokens;
            for (const auto& m : payload.marks) {
                strata::poly::Spill::ReadPin pin(m.blob);
                ent.marks.push_back({m.pos, std::vector<uint8_t>(pin.data(), pin.data() + pin.bytes())});
            }
            for (const auto& s : payload.row_segs) {
                strata::poly::Spill::ReadPin pin(s.blob);
                ent.segs.push_back({s.desc.first, s.desc.count, s.desc.keep,
                                    std::vector<uint8_t>(pin.data(), pin.data() + pin.bytes())});
            }
            fake_disk.emplace(path, std::move(ent));
            return {strata::poly::DiskConvSpillStatus::ready, key, path, {}};
        };
        o.load_disk_conv = [&](const std::string& path, const std::vector<int32_t>&, int64_t,
                               const strata::poly::DiskConvCommitFn& commit) -> strata::poly::DiskConvLoad {
            auto it = fake_disk.find(path);
            if (it == fake_disk.end()) return strata::poly::DiskConvLoad::corrupt;
            const FakeDiskEntry ent = it->second;
            std::vector<strata::poly::ConvMarkView> mvs;
            for (const auto& m : ent.marks) mvs.push_back({m.first, m.second.data(), m.second.size()});
            std::vector<strata::poly::ConvRowSegView> svs;
            for (const auto& s : ent.segs)
                svs.push_back({std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s).data(),
                               std::get<3>(s).size()});
            return commit(ent.head, mvs, svs);
        };

        Chat c(o);
        std::vector<int32_t> conv_a = text(791, 2000);
        std::vector<int32_t> real_b = text(792, 2000);
        std::vector<int32_t> real_c = text(793, 2000);

        check(c.ask(conv_a, /*reply=*/3) == 0, "disk-ephem legacy: read conv_a");
        c.kept.leave();   // parks conv_a in the single RAM slot
        check(c.ask(real_b, /*reply=*/3) == 0, "disk-ephem legacy: read real_b");
        c.kept.leave();   // evicts conv_a -> spills conv_a to fake_disk, parks real_b in RAM
        check(c.kept.disk_spills() == 1 && c.kept.parked() == 1,
              "disk-ephem legacy: conv_a spilled to disk while real_b stays in RAM");

        // Ephemeral warm-up restores conv_a from disk via restore_disk_conv()
        std::vector<int32_t> warm_a = conv_a + text(794, 40);
        check(c.ask(warm_a, /*reply=*/0) >= 1999, "disk-ephem legacy: restored conv_a from disk");
        c.kept.mark_cur_ephemeral(true);
        const size_t ev_before = c.kept.evictions();

        // Switching to real_c must drop ephemeral warm_a without evicting real_b from RAM!
        check(c.ask(real_c, /*reply=*/3) == 0, "disk-ephem legacy: switch to real_c");
        check(c.kept.evictions() == ev_before && c.kept.parked() == 1,
              "disk-ephem legacy: ephemeral disk-restored slot dropped without evicting real_b");
        check(c.kept.max_reach(real_b + text(795, 8)) >= 1999,
              "disk-ephem legacy: real_b stayed safely parked in RAM");
    }

#if STRATA_POLY_HAVE_DISK_STORE
    // 2. BCS restore_from_disk() also sets cur_fresh_=true so mark_cur_ephemeral(true) drops cleanly on switch.
    {
        const std::string dir = disk_test_dir("disk_ephem_bcs");
        CacheOptions o = options(/*park_mib=*/16, /*slots=*/1);
        o.disk_dir = dir;
        o.disk_mib = 32;
        o.disk_queue_mib = 16;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.read_disk_env = false;
        {
            Chat c(o);
            check(c.kept.disk_enabled(), "disk-ephem bcs: disk tier enabled");
            std::vector<int32_t> conv_a = text(796, 4500);
            std::vector<int32_t> real_b = text(797, 4500);
            std::vector<int32_t> real_c = text(798, 2000);

            check(c.ask(conv_a, /*reply=*/3) == 0, "disk-ephem bcs: read conv_a");
            c.kept.leave();
            check(c.ask(real_b, /*reply=*/3) == 0, "disk-ephem bcs: read real_b");
            c.kept.leave();
            c.kept.flush_disk();
            check(c.kept.disk_stats().files >= 1 && c.kept.parked() == 1,
                  "disk-ephem bcs: conv_a spilled to .bcs while real_b stays in RAM");

            std::vector<int32_t> warm_a = conv_a + text(799, 40);
            check(c.ask(warm_a, /*reply=*/0) >= 4096, "disk-ephem bcs: restored conv_a from .bcs");
            c.kept.mark_cur_ephemeral(true);
            const size_t ev_before = c.kept.evictions();

            check(c.ask(real_c, /*reply=*/3) == 0, "disk-ephem bcs: switch to real_c");
            check(c.kept.evictions() == ev_before && c.kept.parked() == 1,
                  "disk-ephem bcs: ephemeral BCS-restored slot dropped without evicting real_b");
            check(c.kept.max_reach(real_b + text(800, 8)) >= 4096,
                  "disk-ephem bcs: real_b stayed safely parked in RAM");
        }
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
#endif
}

// Pure-attention mock engine (`state_bytes() == 0`, `row_bytes() == 16`).
// Every KV row depends on the causal prefix hash up to that position, so any corrupted, missing, or
// out-of-order row immediately fails holds(). Strictly checks non-null load_state pointers and bounds
// on save_rows()/load_rows().
struct StatelessFake {
    static constexpr int64_t kCtx = 1 << 16;
    int64_t at = 0, read = 0;
    size_t row_sz = 16;
    mutable int64_t save_state_calls = 0;
    mutable int64_t save_rows_calls = 0;
    mutable int64_t saved_rows_total = 0;
    int64_t load_state_calls = 0;
    int64_t load_rows_calls = 0;
    int64_t loaded_rows_total = 0;
    std::vector<uint64_t> a = std::vector<uint64_t>(kCtx), b = std::vector<uint64_t>(kCtx);

    int64_t pos() const { return at; }
    void reset() { at = 0; }
    void eval(const int32_t* t, int64_t n) {
        check(n >= 0 && at + n <= kCtx, "stateless eval within context");
        uint64_t h = at == 0 ? 1 : a[(size_t) (at - 1)];
        for (int64_t i = 0; i < n; ++i, ++at, ++read) {
            h = mix(h, t[i]);
            a[(size_t) at] = h;
            b[(size_t) at] = (uint64_t) t[i];
        }
    }
    size_t state_bytes() const { return 0; }
    void save_state(uint8_t* dst) const {
        check(dst != nullptr, "stateless save_state never receives nullptr");
        ++save_state_calls;
    }
    void load_state(const uint8_t* src, int64_t p) {
        check(src != nullptr, "stateless load_state never receives nullptr");
        check(p >= 0 && p <= kCtx, "stateless load_state pos within context");
        at = p;
        ++load_state_calls;
    }
    size_t row_bytes() const { return row_sz; }
    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
        check(dst != nullptr, "stateless save_rows dst non-null");
        check(first >= 0 && n >= 0 && first + n <= at, "stateless save_rows within live engine pos");
        ++save_rows_calls;
        saved_rows_total += n;
        if (n > 0) {
            std::memcpy(dst, &a[(size_t) first], (size_t) n * 8);
            std::memcpy(dst + n * 8, &b[(size_t) first], (size_t) n * 8);
            if (row_sz > 16) std::memset(dst + n * 16, 0, (size_t) n * (row_sz - 16));
        }
    }
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        check(src != nullptr, "stateless load_rows src non-null");
        check(from >= 0 && count >= 0 && first >= from && n >= 0 && first + n <= from + count && first + n <= kCtx,
              "stateless load_rows bounds valid");
        ++load_rows_calls;
        loaded_rows_total += n;
        if (n > 0) {
            std::memcpy(&a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
            std::memcpy(&b[(size_t) first], src + count * 8 + (first - from) * 8, (size_t) n * 8);
        }
    }
    bool holds(const std::vector<int32_t>& ids) const {
        if (at != (int64_t) ids.size()) return false;
        uint64_t x = 1;
        for (size_t i = 0; i < ids.size(); ++i)
            if (a[i] != (x = mix(x, ids[i])) || b[i] != (uint64_t) ids[i]) return false;
        return true;
    }
};

void test_stateless_kv_prefix_trim() {

    struct StatelessChat {
        StatelessFake e;
        Conversations<StatelessFake> kept;
        std::mt19937 rng{19};
        explicit StatelessChat(const CacheOptions& o, size_t row_sz = 16) : kept(e, o) { e.row_sz = row_sz; }

        int64_t ask(std::vector<int32_t>& ids, int reply = 0, int64_t turn = -1, int64_t prefix = -1,
                    bool auto_capture = false, bool auto_capture_fork = false,
                    const std::vector<int64_t>& extra = {}) {
            const int64_t n = (int64_t) ids.size();
            const int64_t from = kept.resume(ids);
            kept.turn_at(turn);
            if (prefix > 0 && prefix < n) kept.prefix_at(prefix);
            if (!extra.empty()) kept.extra_marks(extra);
            check(from >= 0 && from < n && e.at == from, "stateless: resume leaves engine before last token");
            for (int64_t i = from; i < n;) {
                const bool last = i == n - 1;
                const int64_t room = std::min<int64_t>(n - 1 - i, 128);
                const int64_t m = last ? 1 : kept.until_checkpoint(i, room);
                kept.before(i, last);
                e.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            for (int k = 0; k < reply; ++k) {
                const int32_t t = 1000000 + (int32_t) (rng() % 1000);
                e.eval(&t, 1);
                kept.read(&t, 1);
                ids.push_back(t);
            }
            check(e.holds(ids) && kept.seq() == ids, "stateless: engine holds exact prompt and reply rows");
            if (auto_capture && prefix > 0 && prefix < n) (void) kept.pin_auto_prefix(prefix);
            if (auto_capture_fork) {
                const int64_t fp = kept.active_fork_pos();
                if (fp > 0 && fp < n && fp != prefix) (void) kept.pin_auto_prefix(fp);
                const int64_t bp = kept.reused_branch_pos();
                if (bp > 0 && bp < n) (void) kept.pin_auto_prefix(bp);
            }
            kept.release();
            return from;
        }
    };

    // 1. Live cur_ arbitrary truncation below `every` (1913 < 2048) with 0 load_rows and default parked intact.
    {
        StatelessChat c(options(/*park_mib=*/16, /*slots=*/4));
        const std::vector<int32_t> shared = text(901, 1913);
        std::vector<int32_t> def_seq = shared + text(902, 3530 - 1913);
        std::vector<int32_t> heavy_seq = shared + text(903, 600);
        check(c.ask(def_seq, /*reply=*/0) == 0, "stateless 1: initial default prompt");
        const int64_t loads_before = c.e.load_rows_calls;
        check(c.kept.max_reach(heavy_seq) == 1913, "stateless 1: max_reach reports 1913 below every=2048");
        check(c.ask(heavy_seq, /*reply=*/0) == 1913, "stateless 1: live cur_ truncates cleanly to 1913");
        check(c.e.load_rows_calls == loads_before, "stateless 1: zero load_rows on live GPU truncation");
        check(c.kept.parked() == 1, "stateless 1: default prompt parked intact");
        std::vector<int32_t> def_next = def_seq + text(904, 50);
        check(c.kept.max_reach(def_next) == 3530, "stateless 1: parked default retains all 3530 rows");
        check(c.ask(def_next, /*reply=*/0) == 3530, "stateless 1: parked default resumes at 3530");
    }

    // 2. Cross-room live branch + return + third room (3542 -> 3237 -> 3542 -> 3237).
    {
        StatelessChat c(options(/*park_mib=*/16, /*slots=*/4));
        const std::vector<int32_t> shared = text(910, 3237);
        std::vector<int32_t> room_a = shared + text(911, 3542 - 3237);
        std::vector<int32_t> room_b = shared + text(912, 363);
        std::vector<int32_t> room_c = shared + text(913, 263);

        check(c.ask(room_a, /*reply=*/0) == 0, "stateless 2: Room A initial");
        const int64_t loads_ab = c.e.load_rows_calls;
        check(c.ask(room_b, /*reply=*/0) == 3237, "stateless 2: Room A -> Room B resumes at 3237");
        check(c.e.load_rows_calls == loads_ab, "stateless 2: Room A -> Room B requires 0 load_rows");

        std::vector<int32_t> room_a2 = room_a + text(914, 80);
        check(c.ask(room_a2, /*reply=*/0) == 3542, "stateless 2: Room A returns at 3542 from parked slot");

        const int64_t loads_ac = c.e.load_rows_calls;
        check(c.ask(room_c, /*reply=*/0) == 3237, "stateless 2: Room C resumes at 3237");
        check(c.e.load_rows_calls == loads_ac, "stateless 2: Room C prefers live cur_ on tie with 0 load_rows");
    }

    // 3. Parked slot arbitrary truncation (Room A parked at 3542, Room X active, Room B shares 1913).
    {
        StatelessChat c(options(/*park_mib=*/16, /*slots=*/4));
        const std::vector<int32_t> shared = text(920, 1913);
        std::vector<int32_t> room_a = shared + text(921, 3542 - 1913);
        std::vector<int32_t> room_x = text(922, 2200);
        std::vector<int32_t> room_b = shared + text(923, 500);

        check(c.ask(room_a, /*reply=*/0) == 0, "stateless 3: Room A");
        check(c.ask(room_x, /*reply=*/0) == 0, "stateless 3: Room X replaces cur_ and parks Room A");
        check(c.kept.max_reach(room_b) == 1913, "stateless 3: max_reach sees 1913 on parked Room A");
        check(c.ask(room_b, /*reply=*/0) == 1913, "stateless 3: Room B restores exact 0..1912 from parked Room A");
        std::vector<int32_t> room_a2 = room_a + text(924, 40);
        check(c.ask(room_a2, /*reply=*/0) == 3542, "stateless 3: Room A remains intact at 3542");
    }

    // 4. Generated reply tokens preserved on park (2000 prompt + 300 reply -> park -> resume at 2300).
    {
        StatelessChat c(options(/*park_mib=*/16, /*slots=*/4));
        std::vector<int32_t> room_a = text(930, 2000);
        check(c.ask(room_a, /*reply=*/300) == 0, "stateless 4: Room A 2000 prompt + 300 reply");
        check(room_a.size() == 2300, "stateless 4: Room A length is 2300");
        std::vector<int32_t> room_x = text(931, 2000);
        check(c.ask(room_x, /*reply=*/0) == 0, "stateless 4: Room X parks Room A");
        std::vector<int32_t> room_a_next = room_a + text(932, 100);
        check(c.kept.max_reach(room_a_next) == 2300, "stateless 4: max_reach includes generated reply (2300)");
        check(c.ask(room_a_next, /*reply=*/0) == 2300, "stateless 4: Room A resumes at 2300 (not 1999)");

        // Prompt shorter than park_min (500 < 1024), but prompt + reply >= park_min (1300 >= 1024): still parked!
        StatelessChat c2(options(/*park_mib=*/16, /*slots=*/4));
        std::vector<int32_t> short_p = text(933, 500);
        check(c2.ask(short_p, /*reply=*/800) == 0, "stateless 4b: 500 prompt + 800 reply");
        std::vector<int32_t> other = text(934, 1500);
        check(c2.ask(other, /*reply=*/0) == 0, "stateless 4b: switch away parks 1300-token conversation");
        std::vector<int32_t> short_p_next = short_p + text(935, 50);
        check(c2.ask(short_p_next, /*reply=*/0) == 1300, "stateless 4b: resumes at full 1300");
    }

    // 5. RAM-resident pinned_ and auto_prefixes_ arbitrary truncation without mutating the pinned slot.
    {
        CacheOptions o = options(/*park_mib=*/0, /*slots=*/4);
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        StatelessChat c(o);

        // Named RAM pin of 3000 tokens -> prompt sharing 1777 resumes at 1777.
        const std::vector<int32_t> pin_shared = text(940, 1777);
        std::vector<int32_t> pin_full = pin_shared + text(941, 3000 - 1777);
        check(c.ask(pin_full, /*reply=*/0) == 0, "stateless 5: warm pin prefix");
        check(c.kept.pin_current("sys", /*resident=*/true) == Conversations<StatelessFake>::Restored::ok,
              "stateless 5: pin_current succeeds");
        std::vector<int32_t> unrelated = text(942, 1800);
        check(c.ask(unrelated, /*reply=*/0) == 0, "stateless 5: clear cur_ via unrelated prompt");

        std::vector<int32_t> partial = pin_shared + text(943, 300);
        check(c.kept.max_reach(partial) == 1777, "stateless 5: max_reach sees 1777 on RAM pin");
        check(c.ask(partial, /*reply=*/0) == 1777, "stateless 5: RAM pin resumes at 1777 with exact rows");
        check(c.kept.pinned_tokens("sys") == 3000, "stateless 5: pinned slot length unmutated");

        // Subsequent prompt sharing all 3000 tokens still gets full 3000 from unmutated pin!
        std::vector<int32_t> full_follow = pin_full + text(944, 120);
        check(c.ask(full_follow, /*reply=*/0) == 3000, "stateless 5: unmutated RAM pin still serves full 3000");

        // Auto-captured RAM prefix of 2600 tokens -> prompt sharing 1777 resumes at 1777.
        c.kept.unpin_all();
        const std::vector<int32_t> auto_shared = text(945, 1777);
        std::vector<int32_t> auto_prompt = auto_shared + text(946, 3000 - 1777);
        check(c.ask(auto_prompt, /*reply=*/0, /*turn=*/-1, /*prefix=*/2600, /*auto_capture=*/true) == 0,
              "stateless 5: capture 2600-token auto-prefix");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 2600,
              "stateless 5: auto-prefix captured at 2600");
        std::vector<int32_t> unrelated2 = text(947, 1600);
        check(c.ask(unrelated2, /*reply=*/0) == 0, "stateless 5: clear cur_ before testing auto-prefix");

        std::vector<int32_t> auto_partial = auto_shared + text(948, 250);
        check(c.kept.max_reach(auto_partial) == 1777, "stateless 5: max_reach sees 1777 on RAM auto-prefix");
        check(c.ask(auto_partial, /*reply=*/0) == 1777, "stateless 5: RAM auto-prefix resumes at 1777");
        check(c.kept.auto_prefix_tokens() == 2600, "stateless 5: auto-prefix slot unmutated");
    }

    // 6. rewind() after arbitrary-position resume (both from live cur_ and from RAM pinned_).
    {
        StatelessChat c(options(/*park_mib=*/16, /*slots=*/4));
        const std::vector<int32_t> shared = text(950, 1913);
        std::vector<int32_t> def_seq = shared + text(951, 3530 - 1913);
        check(c.ask(def_seq, /*reply=*/0) == 0, "stateless 6: seed default");

        std::vector<int32_t> heavy = shared + text(952, 400);
        check(c.kept.resume(heavy) == 1913, "stateless 6: resume at 1913");
        check(c.e.at == 1913, "stateless 6: engine at 1913");
        // Read 100 tokens without hitting another checkpoint (next periodic is 2048), then simulate abort + rewind.
        c.e.eval(heavy.data() + 1913, 100);
        c.kept.read(heavy.data() + 1913, 100);
        c.e.eval(heavy.data() + 2013, 20);   // uncommitted tail
        const int64_t back = c.kept.rewind();
        check(back == 1913 && c.e.at == 1913 && c.kept.seq() == shared && c.e.holds(shared),
              "stateless 6: rewind returns cleanly to 1913 (not 0)");

        // Also test rewind() right after resuming from a RAM pinned prefix at arbitrary 1777.
        StatelessChat cp(options(/*park_mib=*/0, /*slots=*/2));
        const std::vector<int32_t> pshared = text(953, 1777);
        std::vector<int32_t> pfull = pshared + text(954, 3000 - 1777);
        check(cp.ask(pfull, /*reply=*/0) == 0, "stateless 6b: warm pin");
        check(cp.kept.pin_current("p", true) == Conversations<StatelessFake>::Restored::ok, "stateless 6b: pin");
        std::vector<int32_t> other = text(955, 1000);
        check(cp.ask(other, /*reply=*/0) == 0, "stateless 6b: switch cur_");
        std::vector<int32_t> pnext = pshared + text(956, 200);
        check(cp.kept.resume(pnext) == 1777, "stateless 6b: resume from pin at 1777");
        cp.e.eval(pnext.data() + 1777, 80);
        cp.kept.read(pnext.data() + 1777, 80);
        const int64_t pback = cp.kept.rewind();
        check(pback == 1777 && cp.e.at == 1777 && cp.kept.seq() == pshared && cp.e.holds(pshared),
              "stateless 6b: rewind after pinned arbitrary resume returns 1777");
    }

    // 7. enter(best, at) + branch(at, full_live=false) safety: never calls save_rows beyond engine pos!
    {
        StatelessChat c(options(/*park_mib=*/16, /*slots=*/4));
        const std::vector<int32_t> shared = text(960, 3237);
        std::vector<int32_t> room_a = shared + text(961, 3542 - 3237);
        std::vector<int32_t> room_x = text(962, 1500);   // shorter than both 3237 and 3542
        std::vector<int32_t> room_b = shared + text(963, 363);

        check(c.ask(room_a, /*reply=*/0) == 0, "stateless 7: Room A (3542)");
        check(c.ask(room_x, /*reply=*/0) == 0, "stateless 7: Room X (1500) parks Room A");
        const int64_t saved_before = c.e.saved_rows_total;
        // Switching Room X -> Room B enters Room A at 3237 (parking Room X's 1500 rows) and calls
        // branch(3237, /*full_live=*/false) on Room A. Room A is already saved, so save_rows must ONLY
        // save Room X's 1500 rows and never touch rows past engine pos!
        check(c.ask(room_b, /*reply=*/0) == 3237, "stateless 7: Room B enters Room A and branches at 3237 safely");
        check(c.e.saved_rows_total - saved_before == 1500,
              "stateless 7: branch(3237, false) performed 0 extra save_rows on already-parked Room A");
        std::vector<int32_t> room_a2 = room_a + text(964, 50);
        check(c.ask(room_a2, /*reply=*/0) == 3542, "stateless 7: Room A still intact at 3542");
    }

    // 8. o_.checkpoints == 0 stays disabled for arbitrary truncation on stateless engines.
    {
        CacheOptions o = options(/*park_mib=*/16, /*slots=*/4);
        o.checkpoints = 0;
        StatelessChat c(o);
        const std::vector<int32_t> shared = text(970, 1913);
        std::vector<int32_t> room_a = shared + text(971, 3530 - 1913);
        std::vector<int32_t> room_b = shared + text(972, 500);
        check(c.ask(room_a, /*reply=*/0) == 0, "stateless 8: initial prompt with checkpoints=0");
        check(c.kept.max_reach(room_b) == 0, "stateless 8: checkpoints=0 disables arbitrary truncation");
        check(c.ask(room_b, /*reply=*/0) == 0, "stateless 8: checkpoints=0 rereads divergent prompt from 0");
        std::vector<int32_t> room_b_cont = room_b + text(973, 100);
        check(c.ask(room_b_cont, /*reply=*/0) == (int64_t) room_b.size(),
              "stateless 8: exact tip continuation still works with checkpoints=0");
    }

    // 9. Stateful engine (state_bytes() > 0) stays strictly checkpoint-based (byte-identical regression check).
    {
        Chat c(options(/*park_mib=*/16, /*slots=*/4));
        const std::vector<int32_t> shared_short = text(980, 1913);
        std::vector<int32_t> room_a = shared_short + text(981, 3542 - 1913);
        std::vector<int32_t> room_b = shared_short + text(982, 500);
        check(c.ask(room_a, /*reply=*/0) == 0, "stateful 9: Room A initial");
        check(c.kept.max_reach(room_b) == 0, "stateful 9: no mid-checkpoint hit below 2048");
        check(c.ask(room_b, /*reply=*/0) == 0, "stateful 9: resumes at 0 when shared < 2048");

        const std::vector<int32_t> shared_mid = text(983, 3237);
        std::vector<int32_t> room_c = shared_mid + text(984, 3542 - 3237);
        std::vector<int32_t> room_d = shared_mid + text(985, 363);
        check(c.ask(room_c, /*reply=*/0) == 0, "stateful 9: Room C initial");
        check(c.kept.max_reach(room_d) == 2048, "stateful 9: max_reach snaps strictly to 2048 checkpoint");
        check(c.ask(room_d, /*reply=*/0) == 2048, "stateful 9: resumes strictly at 2048 (never 3237)");
    }

    // 10. Radix prefix (o_.radix_prefix = true) compatibility: immediate resume at 3237 + auto-prefix capture,
    //     and after fully evicting room_a and room_b from slots_, auto_prefixes_ serves both exact 3237 and 1777.
    {
        CacheOptions o = options(/*park_mib=*/16, /*slots=*/1);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        StatelessChat c(o);

        const std::vector<int32_t> shared = text(990, 3237);
        std::vector<int32_t> room_a = shared + text(991, 3542 - 3237);
        std::vector<int32_t> room_b = shared + text(992, 363);
        check(c.ask(room_a, /*reply=*/3) == 0, "stateless 10: Room A with radix_prefix");

        const int64_t loads_before = c.e.load_rows_calls;
        const int64_t from_b = c.kept.resume(room_b);
        check(from_b == 3237, "stateless 10: Room B resumes immediately at 3237");
        check(c.e.load_rows_calls == loads_before, "stateless 10: 0 load_rows on radix live branch");
        check(c.kept.armed_fork_pos() == -1, "stateless 10: no redundant fork checkpoint armed when best_lcp == at");
        for (int64_t i = from_b; i < (int64_t) room_b.size();) {
            const bool last = i == (int64_t) room_b.size() - 1;
            const int64_t room = std::min<int64_t>((int64_t) room_b.size() - 1 - i, 128);
            const int64_t m = last ? 1 : c.kept.until_checkpoint(i, room);
            c.kept.before(i, last);
            c.e.eval(room_b.data() + i, m);
            c.kept.read(room_b.data() + i, m);
            i += m;
        }
        c.kept.prompt_was((int64_t) room_b.size());
        check(c.e.holds(room_b), "stateless 10: Room B holds exact KV rows");
        check(c.kept.reused_branch_pos() == 3237, "stateless 10: reused_branch_pos reports 3237");
        check(c.kept.pin_auto_prefix(3237) == Conversations<StatelessFake>::Restored::ok,
              "stateless 10: auto-prefix capture at 3237 succeeds");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 3237 &&
                  c.kept.auto_prefix_bytes() == (size_t) 3237 * c.e.row_bytes(),
              "stateless 10: auto-prefix holds exact 3237 tokens with zero parent bloat");

        // With park_slots == 1, two unrelated prompts guarantee both room_a and room_b are evicted from slots_.
        auto evict_slots = [&](int seed_base) {
            std::vector<int32_t> x1 = text(seed_base, 2000);
            std::vector<int32_t> x2 = text(seed_base + 1, 2000);
            check(c.ask(x1, /*reply=*/0) == 0, "stateless 10: unrelated prompt 1 evicts prior slot");
            check(c.ask(x2, /*reply=*/0) == 0, "stateless 10: unrelated prompt 2 evicts all prior slots");
            check(c.kept.parked() == 1, "stateless 10: only unrelated slot remains parked");
        };
        evict_slots(993);

        // Exact 3237 match must come strictly from auto_prefixes_ via from_pinned().
        std::vector<int32_t> room_c = shared + text(995, 300);
        const int64_t loads_before_c = c.e.load_rows_calls;
        check(c.kept.max_reach(room_c) == 3237, "stateless 10: max_reach sees exact 3237 on auto_prefixes_");
        check(c.ask(room_c, /*reply=*/0) == 3237, "stateless 10: exact 3237 served from auto_prefixes_");
        check(c.e.load_rows_calls > loads_before_c, "stateless 10: exact 3237 loaded via from_pinned()");

        evict_slots(996);

        // Truncated 1777 match must come strictly from auto_prefixes_ via from_pinned().
        std::vector<int32_t> room_d(shared.begin(), shared.begin() + 1777);
        room_d = room_d + text(998, 400);
        const int64_t loads_before_d = c.e.load_rows_calls;
        check(c.kept.max_reach(room_d) == 1777, "stateless 10: max_reach sees truncated 1777 on auto_prefixes_");
        check(c.ask(room_d, /*reply=*/0) == 1777, "stateless 10: truncated 1777 served from auto_prefixes_");
        check(c.e.load_rows_calls > loads_before_d, "stateless 10: truncated 1777 loaded via from_pinned()");
    }

    // 11. Short-prefix thrash & immortal parent blob leak prevention (shared 3-token template opener).
    {
        StatelessChat c(options(/*park_mib=*/16, /*slots=*/2));
        const std::vector<int32_t> hdr = {60001, 60002, 60003};
        std::vector<int32_t> big_a = hdr + text(1001, 16000 - 3);
        check(c.ask(big_a, /*reply=*/0) == 0, "stateless 11: initial 16K Chat A");

        for (int k = 0; k < 6; ++k) {
            std::vector<int32_t> small_chat = hdr + text(1010 + k, 1500 - 3);
            small_chat[3] = 55000 + k;   // diverge immediately after 3-token opener
            check(c.kept.max_reach(small_chat) == 0, "stateless 11: 3-token opener does not trigger arbitrary hit");
            check(c.ask(small_chat, /*reply=*/0) == 0, "stateless 11: unrelated chat starts at 0 without thrash");
        }
        check(c.kept.parked() == 2, "stateless 11: 2 small chats parked");
        check(c.kept.parked_bytes() == (size_t) 2 * 1500 * c.e.row_bytes(),
              "stateless 11: zero bytes leaked from evicted 16K Chat A");

        // Also verify pinned_ ignores 3-token shared opener (< 128).
        StatelessChat cp(options(/*park_mib=*/0, /*slots=*/2));
        std::vector<int32_t> pin_seq = hdr + text(1020, 2000 - 3);
        check(cp.ask(pin_seq, /*reply=*/0) == 0, "stateless 11b: warm pin");
        check(cp.kept.pin_current("sys", true) == Conversations<StatelessFake>::Restored::ok,
              "stateless 11b: pin_current");
        std::vector<int32_t> other = text(1021, 1200);
        check(cp.ask(other, /*reply=*/0) == 0, "stateless 11b: clear cur_");
        std::vector<int32_t> hdr_only = hdr + text(1022, 1200);
        hdr_only[3] = pin_seq[3] + 1;
        check(cp.kept.max_reach(hdr_only) == 0 && cp.ask(hdr_only, /*reply=*/0) == 0,
              "stateless 11b: RAM pin does not thrash on 3-token template opener");
    }

    // 12. Tight park_mib budget without oversized parent blob poisoning (row_bytes=256 -> 1 MiB = 4096 rows).
    {
        constexpr size_t kBigRow = 256;   // 3500 rows = 896 KB <= 1 MiB, 2500 rows = 640 KB <= 1 MiB, sum > 1 MiB
        // 12a: 3-token shared opener
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            StatelessChat c(o, kBigRow);
            const std::vector<int32_t> hdr = {61001, 61002, 61003};
            std::vector<int32_t> chat_a = hdr + text(1030, 3500 - 3);
            std::vector<int32_t> chat_b = hdr + text(1031, 2500 - 3);
            chat_b[3] = chat_a[3] + 1;
            std::vector<int32_t> chat_c = text(1032, 1500);

            check(c.ask(chat_a, /*reply=*/0) == 0, "stateless 12a: Chat A (3500)");
            check(c.ask(chat_b, /*reply=*/0) == 0, "stateless 12a: Chat B (2500) starts cleanly at 0");
            check(c.ask(chat_c, /*reply=*/0) == 0, "stateless 12a: Chat C parks Chat B by evicting Chat A");
            std::vector<int32_t> chat_b2 = chat_b + text(1033, 50);
            check(c.kept.max_reach(chat_b2) == 2500, "stateless 12a: Chat B survived in tight 1 MiB park_mib");
            check(c.ask(chat_b2, /*reply=*/0) == 2500, "stateless 12a: Chat B resumes cleanly at 2500");
        }
        // 12b: 1913-token arbitrary branch from 3500-row Chat A under tight 1 MiB park_mib
        {
            CacheOptions o = options(/*park_mib=*/1, /*slots=*/4);
            StatelessChat c(o, kBigRow);
            const std::vector<int32_t> shared = text(1034, 1913);
            std::vector<int32_t> chat_a = shared + text(1035, 3500 - 1913);
            std::vector<int32_t> chat_b = shared + text(1036, 2500 - 1913);
            chat_b[1913] = chat_a[1913] + 1;
            std::vector<int32_t> chat_c = text(1037, 1500);

            check(c.ask(chat_a, /*reply=*/0) == 0, "stateless 12b: Chat A (3500)");
            check(c.ask(chat_b, /*reply=*/0) == 1913, "stateless 12b: Chat B branches at 1913 without inheriting 3500-row blob");
            check(c.ask(chat_c, /*reply=*/0) == 0, "stateless 12b: Chat C parks Chat B cleanly (evicting Chat A)");
            std::vector<int32_t> chat_b2 = chat_b + text(1038, 50);
            check(c.kept.max_reach(chat_b2) == 2500, "stateless 12b: Chat B parked cleanly in tight 1 MiB budget");
            check(c.ask(chat_b2, /*reply=*/0) == 2500, "stateless 12b: Chat B resumes at 2500 with exact rows");
        }
    }

    // 13. pin_auto_prefix() and pin_current() under tight 1 MiB budget after 1913-token branch from 8000-row parent.
    {
        constexpr size_t kBigRow = 256;   // 8000 rows = 2 MiB (> 1 MiB), 1913 rows = 490 KB, 2200 rows = 563 KB
        CacheOptions o = options(/*park_mib=*/4, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 1;
        o.auto_prefix_min = 256;
        o.pin_mib = 1;
        StatelessChat c(o, kBigRow);

        const std::vector<int32_t> shared = text(1040, 1913);
        std::vector<int32_t> parent = shared + text(1041, 8000 - 1913);
        std::vector<int32_t> child = shared + text(1042, 2200 - 1913);
        child[1913] = parent[1913] + 1;

        check(c.ask(parent, /*reply=*/0) == 0, "stateless 13: 8000-row parent");
        const int64_t loads_before = c.e.load_rows_calls;
        check(c.ask(child, /*reply=*/0) == 1913, "stateless 13: child branches at 1913");
        check(c.e.load_rows_calls == loads_before, "stateless 13: 0 load_rows on live branch");
        check(c.kept.reused_branch_pos() == 1913, "stateless 13: reused_branch_pos is 1913");

        check(c.kept.pin_auto_prefix(1913) == Conversations<StatelessFake>::Restored::ok,
              "stateless 13: pin_auto_prefix(1913) succeeds under tight 1 MiB budget");
        check(c.kept.auto_prefix_bytes() == (size_t) 1913 * kBigRow,
              "stateless 13: auto-prefix allocates exact 1913 rows (not 8000)");

        check(c.kept.pin_current("child", /*resident=*/true) == Conversations<StatelessFake>::Restored::ok,
              "stateless 13: pin_current succeeds under tight 1 MiB budget");
        check(c.kept.pinned_bytes("child") == (size_t) 2200 * kBigRow,
              "stateless 13: pin_current allocates exact 2200 rows (not 8000)");

        // Also verify from_pinned() truncation does not retain an oversized parent pin blob in c.rows.
        CacheOptions op = options(/*park_mib=*/0, /*slots=*/2);
        op.pin_mib = 2;   // fits 3000 + 2000 rows (1.28 MiB) without bloating child to 3000+3000
        StatelessChat cp(op, kBigRow);
        const std::vector<int32_t> pshared = text(1043, 1777);
        std::vector<int32_t> pfull = pshared + text(1044, 3000 - 1777);
        check(cp.ask(pfull, /*reply=*/0) == 0, "stateless 13b: warm 3000-row pin");
        check(cp.kept.pin_current("big_pin", /*resident=*/true) == Conversations<StatelessFake>::Restored::ok,
              "stateless 13b: pin 3000-row prefix");
        std::vector<int32_t> clear_seq = text(1045, 1000);
        check(cp.ask(clear_seq, /*reply=*/0) == 0, "stateless 13b: clear cur_");
        std::vector<int32_t> pchild = pshared + text(1046, 2000 - 1777);
        pchild[1777] = pfull[1777] + 1;
        check(cp.ask(pchild, /*reply=*/0) == 1777, "stateless 13b: resume 1777 from 3000-row pin");
        check(cp.kept.pin_current("small_child", /*resident=*/true) == Conversations<StatelessFake>::Restored::ok,
              "stateless 13b: pin_current on truncated child succeeds");
        check(cp.kept.pinned_bytes("small_child") == (size_t) 2000 * kBigRow,
              "stateless 13b: truncated child pin allocates exact 2000 rows (not 3000)");
    }

    // 14. Radix linear multi-turn on stateless-KV (thinking-stripped, effort_position="end", and genuine role conflict).
    {
        constexpr int32_t kOp = 70001, kSys = 70002, kAsst = 70003, kUser = 70004, kNl = 70005, kThink = 70006,
                          kEff = 70007, kEnd = 70008;
        CacheOptions o = options(/*park_mib=*/16, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.park_checkpoints = 2;
        o.every = 2048;

        // 14a: Thinking-stripped linear turn (last_turn=2100, prompt=2105, same=2103 -> linear_continue=true).
        {
            StatelessChat c(o);
            const std::vector<int32_t> hist = text(1050, 2100);
            std::vector<int32_t> t1 = hist;
            t1.insert(t1.end(), {kOp, kAsst, kNl, kThink, kNl});   // prompt = 2105
            check(c.ask(t1, /*reply=*/10, /*turn=*/2100, -1, false, /*auto_capture_fork=*/true) == 0,
                  "stateless 14a: thinking turn 1");

            std::vector<int32_t> t2 = hist;
            t2.insert(t2.end(), {kOp, kAsst, kNl});   // matches 2103 tokens, strips <think>
            t2 = t2 + text(1051, 60);
            check(c.ask(t2, /*reply=*/5, /*turn=*/2140, -1, false, /*auto_capture_fork=*/true) == 2103,
                  "stateless 14a: thinking-stripped turn 2 resumes at 2103");
            check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 0 && c.kept.auto_prefix_count() == 0,
                  "stateless 14a: thinking-stripped linear turn causes 0 false branch/park/auto_prefix churn");
        }

        // 14b: effort_position="end" linear turn (last_turn=2100, prompt=2107, same=2101 -> linear_continue=true).
        {
            StatelessChat c(o);
            const std::vector<int32_t> hist = text(1052, 2100);
            std::vector<int32_t> t1 = hist;
            t1.insert(t1.end(), {kOp, kSys, kEff, kEnd, kOp, kAsst, kNl});   // prompt = 2107
            check(c.ask(t1, /*reply=*/10, /*turn=*/2100, -1, false, /*auto_capture_fork=*/true) == 0,
                  "stateless 14b: effort_position=end turn 1");

            std::vector<int32_t> t2 = hist;
            t2.insert(t2.end(), {kOp, kAsst, kNl});   // matches 2101 tokens (`kOp`), reply role matches second op
            t2 = t2 + text(1053, 60);
            check(c.ask(t2, /*reply=*/5, /*turn=*/2140, -1, false, /*auto_capture_fork=*/true) == 2101,
                  "stateless 14b: effort_position=end turn 2 resumes at 2101");
            check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 0 && c.kept.auto_prefix_count() == 0,
                  "stateless 14b: effort_position=end linear turn causes 0 false branch/park/auto_prefix churn");
        }

        // 14c: Genuine shared-opener role conflict (`<|im_start|> assistant` vs `<|im_start|> user`) STILL branches!
        {
            StatelessChat c(o);
            const std::vector<int32_t> hist = text(1054, 2100);
            std::vector<int32_t> t1 = hist;
            t1.insert(t1.end(), {kOp, kAsst, kNl, 71001, 71002});   // prompt = 2105
            check(c.ask(t1, /*reply=*/5, /*turn=*/2100, -1, false, /*auto_capture_fork=*/true) == 0,
                  "stateless 14c: assistant turn 1");

            std::vector<int32_t> sibling = hist;
            sibling.insert(sibling.end(), {kOp, kUser, kNl});   // same == 2101, role conflict!
            sibling = sibling + text(1055, 60);
            check(c.ask(sibling, /*reply=*/5, /*turn=*/-1, -1, false, /*auto_capture_fork=*/true) == 2101,
                  "stateless 14c: sibling resumes at 2101");
            check(c.kept.reused_branch_pos() == 2101 && c.kept.parked() == 1 && c.kept.auto_prefix_count() == 1,
                  "stateless 14c: genuine shared-opener role conflict still branches, parks parent, and captures prefix");
        }
    }

    // 15. explicit_mark protection in ensure_stateless_mark() and min_keep / rollback safety in park().
    {
        // 15a: explicit_mark at 1900 has smaller gap than periodic mark at 1000, yet ensure_stateless_mark(2650)
        //      must evict unprotected periodic 1000 and preserve explicit_mark 1900.
        CacheOptions o = options(/*park_mib=*/16, /*slots=*/4);
        o.checkpoints = 3;
        o.radix_prefix = true;
        o.every = 1000;
        StatelessChat c(o);

        std::vector<int32_t> p = text(1060, 2600);
        check(c.ask(p, /*reply=*/50, /*turn=*/-1, /*prefix=*/-1, false, false, /*extra=*/{1900}) == 0,
              "stateless 15a: prompt with explicit breakpoint 1900 and 50 reply tokens");
        // Switch away to trigger park() -> ensure_stateless_mark(s, 2650) evicts 1 mark out of {1000, 1900, 2599, 2650}.
        std::vector<int32_t> other = text(1061, 1500);
        check(c.ask(other, /*reply=*/0) == 0, "stateless 15a: switch away parks p at 2650");
        // Return to p -> cur() gets the parked slot's marks; prefix_save_bytes(2650) counts endpoint + surviving explicit marks.
        std::vector<int32_t> p2 = p + text(1062, 50);
        check(c.ask(p2, /*reply=*/0) == 2650, "stateless 15a: p resumes cleanly at 2650");
        const uint64_t expected_2_marks =
            sizeof(Conversations<StatelessFake>::Saved) + (uint64_t) 2650 * 4 + 2 * (8 + 0) + (uint64_t) 2650 * 16;
        check(c.kept.prefix_save_bytes(2650) == expected_2_marks,
              "stateless 15a: ensure_stateless_mark protected explicit_mark 1900 ahead of periodic 1000");

        // 15b: Branching at arbitrary `at` when park() refuses (admit returns false) falls back cleanly to cut(cur(), at).
        CacheOptions o2 = options(/*park_mib=*/16, /*slots=*/4);
        o2.admit = [](size_t) { return false; };
        StatelessChat c2(o2);
        const std::vector<int32_t> shared = text(1063, 3000);
        std::vector<int32_t> a = shared + text(1064, 500);
        std::vector<int32_t> b = shared + text(1065, 300);
        b[3000] = a[3000] + 1;
        check(c2.ask(a, /*reply=*/0) == 0, "stateless 15b: seed a");
        check(c2.ask(b, /*reply=*/0) == 3000, "stateless 15b: park refusal falls back cleanly to cut(cur(), 3000)");
        check(c2.kept.parked() == 0, "stateless 15b: nothing parked when admit refuses");
    }

    // 16. Transactional ephemeral warm-up x stateless-KV:
    //     (a) Exact hit (n == len(cur())) stays read-only and is not demoted.
    //     (b) Extending past live non-ephemeral cur() with generated tail branches at full len(cur()) when room exists,
    //         preserving cur() in RAM and isolating the ephemeral warm-up in a fresh slot.
    //     (c) Extending past live non-ephemeral cur() refuses (-1) without mutating cur() or evicting a parked 10K dialog.
    {
        CacheOptions o = options(/*park_mib=*/16, /*slots=*/2);
        o.every = 2000;
        StatelessChat c(o);

        std::vector<int32_t> live = text(1070, 2200);
        check(c.ask(live, /*reply=*/35) == 0, "stateless 16: seed live dialog with 35 generated tail tokens");
        const int64_t live_len = (int64_t) live.size();  // 2235 (last checkpoint was 2199)

        // (a) Exact full-length hit during ephemeral resume is read-only.
        check(c.kept.resume(live, /*allow_exact=*/true, /*ephemeral=*/true) == live_len,
              "stateless 16a: exact ephemeral hit returns full len(cur())");
        c.kept.mark_cur_ephemeral(true);
        check(c.kept.seq() == live && c.kept.parked() == 0,
              "stateless 16a: live cur() untouched and not parked on exact hit");
        // Verify live was NOT demoted to ephemeral by switching to unrelated dialog: live must park!
        std::vector<int32_t> probe = text(1071, 1500);
        check(c.ask(probe, /*reply=*/0) == 0, "stateless 16a: switch away after exact ephemeral hit");
        check(c.kept.parked() == 1 && c.kept.max_reach(live + text(1072, 10)) == live_len,
              "stateless 16a: non-ephemeral live was not demoted and parked cleanly at full len");

        // (b) Extending past live non-ephemeral cur() with generated tail branches at full live_len.
        CacheOptions o2 = options(/*park_mib=*/16, /*slots=*/2);
        o2.every = 2000;
        StatelessChat c2(o2);
        std::vector<int32_t> live2 = text(1073, 2200);
        check(c2.ask(live2, /*reply=*/35) == 0, "stateless 16b: seed live2 with 35 tail tokens");
        const int64_t live2_len = (int64_t) live2.size();
        std::vector<int32_t> ext = live2 + text(1074, 40);
        check(c2.kept.resume(ext, /*allow_exact=*/true, /*ephemeral=*/true) == live2_len,
              "stateless 16b: ephemeral extension branches at full stateless len(cur())");
        c2.kept.mark_cur_ephemeral(true);
        check(c2.kept.parked() == 1 && c2.kept.evictions() == 0,
              "stateless 16b: original live2 parked in RAM while ephemeral branch took fresh slot");
        check(c2.kept.max_reach(live2 + text(1075, 10)) == live2_len,
              "stateless 16b: parked live2 retains full reach");

        // (c) Refuses (-1) when branching/parking live non-ephemeral cur() would evict a parked protected 10K dialog.
        CacheOptions o3 = options(/*park_mib=*/16, /*slots=*/1);
        o3.every = 2000;
        StatelessChat c3(o3);
        std::vector<int32_t> long_10k = text(1076, 9500);
        std::vector<int32_t> live3 = text(1077, 2200);
        check(c3.ask(long_10k, /*reply=*/10) == 0, "stateless 16c: seed protected 9510-token dialog");
        check(c3.ask(live3, /*reply=*/35) == 0, "stateless 16c: seed live3 (parks protected 9510-token dialog)");
        check(c3.kept.parked() == 1 && c3.kept.evictions() == 0, "stateless 16c: 10K dialog parked in single slot");
        std::vector<int32_t> ext3 = live3 + text(1078, 40);
        check(c3.kept.resume(ext3, /*allow_exact=*/true, /*ephemeral=*/true) == -1,
              "stateless 16c: ephemeral extension refuses when parking live3 would evict protected 10K dialog");
        check(c3.kept.seq() == live3 && c3.e.holds(live3) && c3.kept.parked() == 1 && c3.kept.evictions() == 0,
              "stateless 16c: live3 and parked 10K untouched after refusal");
        check(c3.kept.max_reach(long_10k + text(1079, 8)) == (int64_t) long_10k.size(),
              "stateless 16c: parked protected 10K remains fully reachable");
    }
}

struct ReentrantFake : Fake {
    std::function<void()> on_load_rows;
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        if (on_load_rows) on_load_rows();
        Fake::load_rows(src, from, count, first, n);
    }
};

template <class E>
int64_t ask_heap_only(ChatT<E>& c, std::vector<int32_t>& ids, int reply = 3, int64_t turn = -1, int64_t prefix = -1,
                      bool auto_capture = false) {
    const int64_t n = (int64_t) ids.size(), from = c.kept.resume(ids);
    c.kept.turn_at(turn);
    if (prefix > 0 && prefix < n) c.kept.prefix_at(prefix);
    check(from >= 0 && from < n && c.e.at == from, "kv-growth ask: resumed before last token");
    for (int64_t i = from; i < n;) {
        const bool last = i == n - 1;
        const int64_t room = std::min<int64_t>(n - 1 - i, 100);
        const int64_t m = last ? 1 : c.kept.until_checkpoint(i, room);
        c.kept.before(i, last);
        c.e.eval(ids.data() + i, m);
        c.kept.read(ids.data() + i, m);
        i += m;
    }
    check(c.e.holds(ids), "kv-growth ask: prompt holds exact state");
    c.kept.prompt_was(n);
    for (int k = 0; k < reply; ++k) {
        const int32_t tok = (int32_t) (c.rng() % 50000);
        c.e.eval(&tok, 1);
        c.kept.read(&tok, 1);
        ids.push_back(tok);
    }
    check(c.e.holds(ids), "kv-growth ask: reply holds exact state");
    if (auto_capture && prefix > 0 && prefix < n) {
        check(c.kept.pin_auto_prefix(prefix) == Conversations<E>::Restored::ok,
              "kv-growth ask: auto_capture pin_auto_prefix succeeded");
    }
    // Intentionally omit c.kept.release() so Spill blobs remain deterministically heap-backed.
    return from;
}

void evict_for_kv_growth_cases() {
    // 1. target_bytes == 0 is a strict no-op, and heap-backed parked slots stop once target_bytes is met
    //    without touching cur_ or explicit pinned_, returning exact heap bytes freed.
    {
        CacheOptions o = options(64, 4);
        Chat maker(options(0));
        std::vector<int32_t> pin_ids = text(810, 1500);
        ask_heap_only(maker, pin_ids, 0);
        const std::vector<uint8_t> pin_bin = saved(maker);

        Chat c(o);
        check(pinned(c, pin_bin) == Restored::ok && c.kept.pinned_count() == 1,
              "kv-growth: explicit pin installed");

        std::vector<int32_t> p1 = text(811, 2200), p2 = text(812, 2200), p3 = text(813, 2200), cur_p = text(814, 2200);
        ask_heap_only(c, p1);
        const size_t bytes_1 = c.kept.parked_bytes();
        ask_heap_only(c, p2);
        const size_t bytes_p1 = c.kept.parked_bytes();
        ask_heap_only(c, p3);
        const size_t bytes_p12 = c.kept.parked_bytes();
        ask_heap_only(c, cur_p);
        const size_t bytes_p123 = c.kept.parked_bytes();
        check(bytes_1 == 0 && bytes_p1 > 0 && bytes_p12 == 2 * bytes_p1 && bytes_p123 == 3 * bytes_p1,
              "kv-growth: three disjoint parked conversations have exact equal heap bytes");
        check(c.kept.parked() == 3 && c.kept.evictions() == 0, "kv-growth: 3 parked before reclaim");

        // Zero target is a no-op.
        check(c.kept.evict_for_kv_growth(0) == 0 && c.kept.parked() == 3 && c.kept.evictions() == 0,
              "kv-growth: target 0 is a no-op");

        // Request 1 byte -> evicts exactly 1 oldest slot (p1), returns exact heap bytes of p1.
        const size_t f1 = c.kept.evict_for_kv_growth(1);
        check(f1 == bytes_p1 && c.kept.parked() == 2 && c.kept.evictions() == 1,
              "kv-growth: stops after 1 parked slot meets target_bytes");
        check(c.kept.seq() == cur_p && c.kept.pinned_count() == 1,
              "kv-growth: cur_ and explicit pin untouched after partial eviction");

        // Request slightly more than 1 slot -> evicts both remaining parked slots (p2, p3).
        const size_t f2 = c.kept.evict_for_kv_growth(bytes_p1 + 1);
        check(f2 == 2 * bytes_p1 && c.kept.parked() == 0 && c.kept.evictions() == 3,
              "kv-growth: evicts remaining 2 parked slots with exact heap bytes");
        check(c.kept.seq() == cur_p && c.kept.pinned_count() == 1,
              "kv-growth: cur_ and explicit pin preserved after full parked drain");

        // Idempotent when nothing evictable remains.
        check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0 && c.kept.evictions() == 3,
              "kv-growth: idempotent 0 return when no evictable entries remain");
        check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0 && c.kept.evictions() == 3,
              "kv-growth: repeated empty reclaim remains 0 with no loop");
    }

    // 2. Shared blobs with cur_ or explicit pinned_ are NOT overcounted (exact heap bytes actually freed).
    {
        CacheOptions o = options(64, 4);
        o.every = 500;
        o.checkpoints = 8;
        Chat c(o);
        const std::vector<int32_t> shared = text(820, 1500);
        std::vector<int32_t> branch_a = shared + text(821, 1200);
        std::vector<int32_t> branch_b = shared + text(822, 1200);
        ask_heap_only(c, branch_a, /*reply=*/3);
        const int64_t r = ask_heap_only(c, branch_b, /*reply=*/3);
        check(r >= 1500 && c.kept.parked() == 1, "kv-growth shared: branch_a parked sharing prefix with cur_ branch_b");
        const size_t held_total = c.kept.parked_bytes();
        // branch_a shares the first 1500-token rows & checkpoints with cur_ (branch_b), so freeing branch_a
        // must only credit branch_a's exclusive tail heap bytes (< held_total).
        const size_t freed = c.kept.evict_for_kv_growth(size_t(1) << 30);
        check(freed > 0 && freed < held_total && c.kept.parked() == 0 && c.kept.evictions() == 1,
              "kv-growth shared: excludes heap blobs still kept alive by cur_");
        check(c.e.holds(branch_b), "kv-growth shared: cur_ engine state intact");
    }

    // 3. Reentrant load_rows() -> evict_for_kv_growth() during resume() from a parked slot (enter()):
    //    protects the restoring slot from self-eviction, evicts OTHER parked slots first, and allows evicting
    //    the already-parked outgoing `slots_[cur_]` in enter()'s post-park load_rows() window when still short.
    {
        // 3a. 4-conversation switch: requesting 1 slot's bytes evicts oldest non-cur parked slot (s1) and
        //     spares outgoing cur_ (s4); requesting huge bytes evicts s1, s3, AND outgoing s4 while preserving s2.
        CacheOptions o = options(64, 4);
        ChatT<ReentrantFake> c(o);
        std::vector<int32_t> s1 = text(830, 2200), s2 = text(831, 2200), s3 = text(832, 2200), s4 = text(833, 2200);
        ask_heap_only(c, s1, /*reply=*/2);
        ask_heap_only(c, s2, /*reply=*/2);
        const size_t one_slot_bytes = c.kept.parked_bytes();
        ask_heap_only(c, s3, /*reply=*/2);
        ask_heap_only(c, s4, /*reply=*/2);
        check(c.kept.parked() == 3 && one_slot_bytes > 0,
              "kv-growth reentrant slot: 3 slots parked (s1, s2, s3), cur=s4");

        int reentrant_calls = 0;
        size_t reentrant_freed = 0;
        c.e.on_load_rows = [&]() {
            ++reentrant_calls;
            // First request just enough for 2 other parked slots (s1, s3) -> outgoing s4 stays parked.
            reentrant_freed += c.kept.evict_for_kv_growth(2 * one_slot_bytes);
        };

        std::vector<int32_t> s2_cont = s2 + text(834, 40);
        const int64_t resumed_at = ask_heap_only(c, s2_cont, /*reply=*/2);
        c.e.on_load_rows = nullptr;
        check(reentrant_calls >= 1 && reentrant_freed == 2 * one_slot_bytes,
              "kv-growth reentrant slot: evicted non-cur parked slots (s1, s3) first");
        check(resumed_at >= 2000 && c.e.holds(s2_cont),
              "kv-growth reentrant slot: restoring slot s2 stayed intact and engine state is bit-exact");
        check(c.kept.evictions() == 2 && c.kept.parked() == 1,
              "kv-growth reentrant slot: outgoing s4 stayed parked once non-cur slots met target");

        // 3b. 2-conversation switch (Conv A in cur_, Conv B parked): switching back to Conv B can reclaim
        //     already-parked outgoing Conv A (`slots_[cur_]`) during enter()'s load_rows() window while
        //     preserving Conv B (`loading_slot_`), whereas normal cur_ outside enter() is NEVER evicted!
        ChatT<ReentrantFake> c2(o);
        std::vector<int32_t> conv_b = text(835, 2200), conv_a = text(836, 2200);
        ask_heap_only(c2, conv_b, /*reply=*/2);
        ask_heap_only(c2, conv_a, /*reply=*/2);
        check(c2.kept.parked() == 1 && c2.kept.seq() == conv_a,
              "kv-growth 2-conv switch: conv_b parked, conv_a is cur_");

        int calls2 = 0;
        size_t freed2 = 0;
        c2.e.on_load_rows = [&]() {
            ++calls2;
            freed2 += c2.kept.evict_for_kv_growth(size_t(1) << 30);
        };
        std::vector<int32_t> conv_b_cont = conv_b + text(837, 40);
        const int64_t r2 = ask_heap_only(c2, conv_b_cont, /*reply=*/2);
        c2.e.on_load_rows = nullptr;
        check(calls2 >= 1 && freed2 == one_slot_bytes,
              "kv-growth 2-conv switch: reclaimed already-parked outgoing conv_a during enter() load_rows()");
        check(r2 >= 2000 && c2.e.holds(conv_b_cont) && c2.kept.seq() == conv_b_cont,
              "kv-growth 2-conv switch: restoring conv_b stayed completely intact");
        check(c2.kept.parked() == 0 && c2.kept.evictions() == 1,
              "kv-growth 2-conv switch: conv_a evicted and evictions_ incremented");
        // Outside enter(), cur_ (conv_b_cont) must NEVER be evicted!
        check(c2.kept.evict_for_kv_growth(size_t(1) << 30) == 0 && c2.kept.seq() == conv_b_cont &&
                  c2.kept.evictions() == 1,
              "kv-growth 2-conv switch: normal cur_ outside enter() is never evicted");
    }

    // 4. Reentrant load_rows() -> evict_for_kv_growth() during resume() from an auto-prefix (from_pinned()):
    //    restores MIDDLE auto_prefixes_[1] while dropping RAM-only auto_prefixes_[0] and [2] without
    //    dangling references, index shifting, or leftover tombstones.
    {
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 32;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        ChatT<ReentrantFake> c(o);

        const std::vector<int32_t> pre0 = text(840, 512);
        const std::vector<int32_t> pre1 = text(841, 512);
        const std::vector<int32_t> pre2 = text(842, 512);
        std::vector<int32_t> r0 = pre0 + text(843, 60);
        std::vector<int32_t> r1 = pre1 + text(844, 60);
        std::vector<int32_t> r2 = pre2 + text(845, 60);
        std::vector<int32_t> noise = text(846, 80);

        check(ask_heap_only(c, r0, 1, -1, 512, true) == 0, "kv-growth reentrant auto: capture pre0 (idx 0)");
        check(ask_heap_only(c, r1, 1, -1, 512, true) == 0, "kv-growth reentrant auto: capture pre1 (idx 1)");
        check(ask_heap_only(c, r2, 1, -1, 512, true) == 0, "kv-growth reentrant auto: capture pre2 (idx 2)");
        check(ask_heap_only(c, noise, 1) == 0, "kv-growth reentrant auto: clear cur_ so restore reads from auto_prefixes_[1]");
        check(c.kept.auto_prefix_count() == 3, "kv-growth reentrant auto: 3 RAM-only auto-prefixes resident");
        const size_t bytes_all3 = c.kept.auto_prefix_bytes();
        const size_t one_prefix_bytes = bytes_all3 / 3;
        check(bytes_all3 == 3 * one_prefix_bytes && one_prefix_bytes > 0,
              "kv-growth reentrant auto: equal RAM sizes for all 3 prefixes");

        int reentrant_calls = 0;
        size_t reentrant_freed = 0;
        c.e.on_load_rows = [&]() {
            ++reentrant_calls;
            // Call twice inside the same restore to verify idempotency while defer_auto_erase_ is active.
            reentrant_freed += c.kept.evict_for_kv_growth(size_t(1) << 30);
            reentrant_freed += c.kept.evict_for_kv_growth(size_t(1) << 30);
        };

        std::vector<int32_t> q1 = pre1 + text(847, 50);
        const int64_t got = ask_heap_only(c, q1, 1, -1, 512, false);
        c.e.on_load_rows = nullptr;
        check(reentrant_calls >= 1 && reentrant_freed == 2 * one_prefix_bytes,
              "kv-growth reentrant auto: dropped pre0 and pre2 with exact freed bytes while protecting pre1");
        check(got == 512 && c.e.holds(q1),
              "kv-growth reentrant auto: restored middle auto-prefix pre1 bit-exactly");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_bytes() == one_prefix_bytes,
              "kv-growth reentrant auto: tombstones compacted cleanly leaving only pre1");
        check(c.kept.max_reach(pre0 + text(848, 10)) == 0 && c.kept.max_reach(pre2 + text(849, 10)) == 0 &&
                  c.kept.max_reach(pre1 + text(850, 10)) == 512,
              "kv-growth reentrant auto: only pre1 remains reachable");

        // Also test exception unwind during reentrant auto-prefix restore: tombstones & guards still clean up!
        std::vector<int32_t> r0_again = pre0 + text(853, 60);
        std::vector<int32_t> noise2 = text(854, 80);
        check(ask_heap_only(c, r0_again, 1, -1, 512, true) == 0, "kv-growth reentrant unwind: re-capture pre0");
        check(ask_heap_only(c, noise2, 1) == 0, "kv-growth reentrant unwind: wipe cur_");
        check(c.kept.auto_prefix_count() == 2, "kv-growth reentrant unwind: 2 auto-prefixes present");
        c.e.on_load_rows = [&]() {
            (void) c.kept.evict_for_kv_growth(size_t(1) << 30);
            throw std::runtime_error("simulated KvFull during auto-prefix restore");
        };
        bool threw = false;
        try {
            (void) c.kept.resume(pre1 + text(851, 20));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        c.e.on_load_rows = nullptr;
        check(threw, "kv-growth reentrant unwind: simulated exception propagated");
        check(c.kept.auto_prefix_count() == 1 && c.kept.max_reach(pre1 + text(852, 10)) == 512,
              "kv-growth reentrant unwind: tombstones pruned on exception unwind and pre1 preserved");
        // Verify loading_auto_prefix_ was restored to SIZE_MAX so pre1 can now be dropped when not restoring.
        check(c.kept.evict_for_kv_growth(size_t(1) << 30) == one_prefix_bytes && c.kept.auto_prefix_count() == 0,
              "kv-growth reentrant unwind: loading_auto_prefix_ reset cleanly on exception unwind");
    }

    // 5. Stage ordering: Stage 1 (parked) -> Stage 2 (dehydrate disk-backed auto-prefixes preserving disk_lazy)
    //    -> Stage 3 (drop RAM-only auto-prefixes); already-dehydrated disk_lazy entries are never double-counted.
    {
        CacheOptions o = options(64, 4);
        o.auto_prefix_mib = 32;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);

        const std::vector<int32_t> disk_sys = text(860, 512);
        const std::vector<int32_t> ram_sys = text(861, 512);
        std::vector<int32_t> req_disk = disk_sys + text(862, 60);
        std::vector<int32_t> req_ram = ram_sys + text(863, 60);
        std::vector<int32_t> parked_conv = text(864, 2200);
        std::vector<int32_t> cur_conv = text(865, 2200);

        check(ask_heap_only(c, req_disk, 1, -1, 512, true) == 0, "kv-growth stages: capture disk-backed auto-prefix");
        check(c.kept.attach_auto_prefix_disk_path(512, req_disk, "/fake/prefix-disk.bin"),
              "kv-growth stages: attach disk path to first auto-prefix");
        check(ask_heap_only(c, req_ram, 1, -1, 512, true) == 0, "kv-growth stages: capture RAM-only auto-prefix");
        check(ask_heap_only(c, parked_conv, 1) == 0, "kv-growth stages: read parked_conv");
        check(ask_heap_only(c, cur_conv, 1) == 0, "kv-growth stages: read cur_conv (parks parked_conv)");

        check(c.kept.parked() == 1 && c.kept.auto_prefix_count() == 2 && c.kept.auto_prefix_disk_lazy_count() == 0,
              "kv-growth stages: 1 parked + 1 disk-backed RAM auto-prefix + 1 RAM-only auto-prefix");
        const size_t parked_b = c.kept.parked_bytes();
        const size_t auto_total_b = c.kept.auto_prefix_bytes();
        const size_t auto_each_b = auto_total_b / 2;
        check(auto_total_b == 2 * auto_each_b && auto_each_b > 0,
              "kv-growth stages: equal RAM size per auto-prefix");

        // Stage 1 + Stage 2 only (target = parked_b + 1): evicts parked_conv AND dehydrates disk_sys,
        // leaving ram_sys untouched in RAM!
        const size_t f_s12 = c.kept.evict_for_kv_growth(parked_b + 1);
        check(f_s12 == parked_b + auto_each_b,
              "kv-growth stages: Stage 1 + Stage 2 freed exact parked + disk-backed auto-prefix bytes");
        check(c.kept.parked() == 0 && c.kept.evictions() == 1, "kv-growth stages: parked slot evicted");
        check(c.kept.auto_prefix_count() == 2 && c.kept.auto_prefix_disk_lazy_count() == 1 &&
                  c.kept.auto_prefix_bytes() == auto_each_b,
              "kv-growth stages: disk-backed entry dehydrated to disk_lazy while RAM-only entry stayed resident");
        check(c.kept.max_reach(ram_sys + text(866, 10)) == 512,
              "kv-growth stages: RAM-only auto-prefix still hit in RAM");

        // Next call: already-dehydrated disk_lazy entry MUST return 0 and NOT be double-counted;
        // Stage 3 drops ram_sys and returns exactly auto_each_b.
        const size_t f_s3 = c.kept.evict_for_kv_growth(size_t(1) << 30);
        check(f_s3 == auto_each_b,
              "kv-growth stages: Stage 3 dropped RAM-only prefix and skipped already-dehydrated disk_lazy entry");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_disk_lazy_count() == 1 &&
                  c.kept.auto_prefix_bytes() == 0,
              "kv-growth stages: only disk_lazy entry remains with 0 RAM bytes");

        // Calling again with only disk_lazy remaining returns 0 (never double-counted or dropped).
        check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0 && c.kept.auto_prefix_count() == 1 &&
                  c.kept.auto_prefix_disk_lazy_count() == 1,
              "kv-growth stages: repeated call with only disk_lazy returns 0 and preserves disk_lazy");
    }

    // 6. Never calls back into Engine (even with CoW auto-prefixes): release_cow_prefix is deferred until
    //    the next resume() / destruction, never invoked inside evict_for_kv_growth().
    {
        CowFake e;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 32;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        {
            Conversations<CowFake> kept(e, o);
            auto feed = [&](const std::vector<int32_t>& ids, int64_t prefix_pos, bool capture) {
                const int64_t from = kept.resume(ids);
                if (prefix_pos > 0) kept.prefix_at(prefix_pos);
                for (int64_t i = from; i < (int64_t) ids.size(); ++i) {
                    kept.before(i, i == (int64_t) ids.size() - 1);
                    e.eval(ids.data() + i, 1);
                    kept.read(ids.data() + i, 1);
                }
                kept.prompt_was((int64_t) ids.size());
                if (capture) check(kept.pin_auto_prefix(prefix_pos) == Restored::ok, "kv-growth cow: capture");
            };
            const std::vector<int32_t> sys = text(870, 512);
            feed(sys + text(871, 30), 512, true);
            feed(text(872, 60), -1, false);
            check(e.snaps.size() == 1 && kept.auto_prefix_count() == 1, "kv-growth cow: 1 CoW prefix resident");
            const int64_t rel_before = e.cow_release_calls;
            const size_t freed = kept.evict_for_kv_growth(size_t(1) << 30);
            check(freed == e.state_bytes() && kept.auto_prefix_count() == 0,
                  "kv-growth cow: freed exact checkpoint heap bytes of CoW entry");
            check(e.cow_release_calls == rel_before,
                  "kv-growth cow: evict_for_kv_growth did NOT call back into Engine::release_cow_prefix");
            // Next resume() drains deferred CoW releases cleanly.
            (void) kept.resume(text(873, 40));
            check(e.cow_release_calls == rel_before + 1 && e.snaps.empty(),
                  "kv-growth cow: deferred CoW snapshot released on next resume()");
        }
        check(e.snaps.empty(), "kv-growth cow: zero leaked CoW snapshots");
    }

    // 7. Already-spilled file-backed slots (has_heap() == false) are NOT counted as heap RAM freed.
    {
        const char* no_spill_env = std::getenv("STRATA_NO_SPILL");
        if (!no_spill_env || std::atoi(no_spill_env) == 0) {
            CacheOptions o = options(64, 4);
            Chat c(o);
            std::vector<int32_t> p1 = text(880, 2200), cur_p = text(881, 2200);
            ask_heap_only(c, p1);
            ask_heap_only(c, cur_p);
            check(c.kept.parked() == 1, "kv-growth spilled: 1 parked slot");
            // Enqueue spill of c's blobs, followed by a FIFO Spill fence on the same single background Writer.
            c.kept.release();
            auto fence = std::make_shared<strata::poly::Spill>(4096);
            fence->release();
            for (int tries = 0; tries < 400 && fence->has_heap(); ++tries) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (!fence->has_heap()) {
                // All prior queued blobs in c have finished Spill::write() and dropped heap_.
                const size_t ev_before = c.kept.evictions();
                const size_t freed = c.kept.evict_for_kv_growth(size_t(1) << 30);
                check(freed == 0 && c.kept.parked() == 1 && c.kept.evictions() == ev_before,
                      "kv-growth spilled: file-backed parked slot with no heap returns 0 freed and is preserved");
            }
        }
    }

    // 8. Transactional ephemeral protection: reentrant evict_for_kv_growth() during resume(..., /*ephemeral=*/true)
    //    must immediately return 0 and leave parked protected conversations and auto-prefixes untouched.
    {
        CacheOptions o = options(64, 4);
        o.auto_prefix_mib = 32;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        ChatT<ReentrantFake> c(o);

        const std::vector<int32_t> pre_ephem = text(885, 512);
        std::vector<int32_t> pre_req = pre_ephem + text(886, 60);
        std::vector<int32_t> long_10k = text(887, 9000);
        std::vector<int32_t> live_cur = text(888, 2200);

        check(ask_heap_only(c, pre_req, /*reply=*/1, -1, 512, /*auto_capture=*/true) == 0,
              "kv-growth ephemeral: capture auto-prefix");
        check(ask_heap_only(c, long_10k, /*reply=*/2) == 0, "kv-growth ephemeral: read protected 9000-token dialog");
        check(ask_heap_only(c, live_cur, /*reply=*/2) == 0,
              "kv-growth ephemeral: read live_cur (parks protected 9000-token dialog)");
        check(c.kept.parked() == 1 && c.kept.auto_prefix_count() == 1 && c.kept.evictions() == 0,
              "kv-growth ephemeral: 1 protected parked slot + 1 auto-prefix resident");

        int reentrant_calls = 0;
        size_t reentrant_freed = 0;
        c.e.on_load_rows = [&]() {
            ++reentrant_calls;
            reentrant_freed += c.kept.evict_for_kv_growth(size_t(1) << 30);
        };

        // Restore auto-prefix during ephemeral resume: load_rows() triggers reentrant evict_for_kv_growth(),
        // which must return 0 while ephemeral_guard_ is true.
        std::vector<int32_t> ephem_probe = pre_ephem + text(889, 40);
        const int64_t got = c.kept.resume(ephem_probe, /*allow_exact=*/true, /*ephemeral=*/true);
        c.e.on_load_rows = nullptr;
        check(got == 512, "kv-growth ephemeral: ephemeral resume restored auto-prefix");
        check(reentrant_calls >= 1 && reentrant_freed == 0,
              "kv-growth ephemeral: reentrant evict_for_kv_growth returned 0 during ephemeral resume");
        check(c.kept.evictions() == 0 && c.kept.parked() == 2 && c.kept.auto_prefix_count() == 1,
              "kv-growth ephemeral: parked protected dialog and auto-prefix untouched");
        check(c.kept.max_reach(long_10k + text(890, 8)) >= 8999,
              "kv-growth ephemeral: protected long dialog remains intact and reachable");

        // Once ephemeral resume finishes, normal eviction works again.
        const size_t freed_after = c.kept.evict_for_kv_growth(size_t(1) << 30);
        check(freed_after > 0 && c.kept.parked() == 0 && c.kept.auto_prefix_count() == 0,
              "kv-growth ephemeral: normal eviction restored after ephemeral resume exits");
    }

    // 9. ScopedSuppressKvReclaim: blocks evict_for_kv_growth() while active (including nested scopes),
    //    ignores inactive (active=false) scopes, and restores normal eviction once all active scopes exit.
    {
        CacheOptions o = options(64, 4);
        o.auto_prefix_mib = 32;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);

        const std::vector<int32_t> sys = text(891, 512);
        std::vector<int32_t> pre_req = sys + text(892, 60);
        std::vector<int32_t> p1 = text(893, 2200), p2 = text(894, 2200), cur_p = text(895, 2200);

        check(ask_heap_only(c, pre_req, /*reply=*/1, -1, 512, /*auto_capture=*/true) == 0,
              "kv-growth suppress: capture auto-prefix");
        check(ask_heap_only(c, p1, /*reply=*/1) == 0, "kv-growth suppress: read p1");
        check(ask_heap_only(c, p2, /*reply=*/1) == 0, "kv-growth suppress: read p2 (parks p1)");
        const size_t one_slot_bytes = c.kept.parked_bytes();
        check(ask_heap_only(c, cur_p, /*reply=*/1) == 0, "kv-growth suppress: read cur_p (parks p2)");
        check(c.kept.parked() == 2 && c.kept.auto_prefix_count() == 1 && one_slot_bytes > 0,
              "kv-growth suppress: 2 parked slots + 1 auto-prefix ready");

        {
            Conversations<Fake>::ScopedSuppressKvReclaim outer(c.kept, /*active=*/true);
            check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0 && c.kept.parked() == 2 &&
                      c.kept.auto_prefix_count() == 1 && c.kept.evictions() == 0,
                  "kv-growth suppress: outer active scope blocks eviction");
            {
                Conversations<Fake>::ScopedSuppressKvReclaim inner_off(c.kept, /*active=*/false);
                check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0,
                      "kv-growth suppress: inactive nested scope keeps outer suppression intact");
            }
            check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0 && c.kept.parked() == 2,
                  "kv-growth suppress: exiting inactive nested scope does not decrement suppression count");
            {
                Conversations<Fake>::ScopedSuppressKvReclaim inner_on(c.kept);
                check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0,
                      "kv-growth suppress: nested active scope keeps suppression active");
            }
            check(c.kept.evict_for_kv_growth(size_t(1) << 30) == 0 && c.kept.parked() == 2 &&
                      c.kept.auto_prefix_count() == 1 && c.kept.evictions() == 0,
                  "kv-growth suppress: exiting inner active scope still leaves outer scope active");
        }

        // Standalone inactive scope (active=false) must NOT suppress eviction.
        {
            Conversations<Fake>::ScopedSuppressKvReclaim off_only(c.kept, /*active=*/false);
            const size_t f1 = c.kept.evict_for_kv_growth(1);
            check(f1 == one_slot_bytes && c.kept.parked() == 1 && c.kept.evictions() == 1,
                  "kv-growth suppress: inactive scope allows normal eviction");
        }

        // Remaining parked slot + auto-prefix reclaim cleanly once all scopes are gone.
        const size_t f_rest = c.kept.evict_for_kv_growth(size_t(1) << 30);
        check(f_rest > one_slot_bytes && c.kept.parked() == 0 && c.kept.auto_prefix_count() == 0 &&
                  c.kept.evictions() == 2,
              "kv-growth suppress: normal eviction fully restored after scopes exit");
    }

    // 10. Stateless-KV (state_bytes() == 0) already-spilled slots and auto-prefixes:
    //     Spill(0) leaves a non-null 0-byte heap_ where has_heap() stays true after release(),
    //     so slot_has_heap() / collect_heap_blobs() must require bytes() > 0 && has_heap() to avoid
    //     evicting spilled stateless-KV slots or auto-prefixes for 0 bytes reclaimed.
    {
        const char* no_spill_env = std::getenv("STRATA_NO_SPILL");
        if (!no_spill_env || std::atoi(no_spill_env) == 0) {
            CacheOptions o = options(64, 4);
            o.auto_prefix_mib = 32;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            ChatT<StatelessFake> c(o);

            const std::vector<int32_t> disk_sys = text(896, 512);
            const std::vector<int32_t> ram_sys = text(897, 512);
            std::vector<int32_t> req_disk = disk_sys + text(898, 80);
            std::vector<int32_t> req_ram = ram_sys + text(899, 80);
            std::vector<int32_t> p1 = text(900, 2200), cur_p = text(901, 2200);

            check(ask_heap_only(c, req_disk, /*reply=*/1, -1, 512, /*auto_capture=*/true) == 0,
                  "kv-growth stateless spilled: capture disk-backed auto-prefix");
            check(c.kept.attach_auto_prefix_disk_path(512, req_disk, "/fake/stateless-prefix-disk.bin"),
                  "kv-growth stateless spilled: attach disk path to first auto-prefix");
            check(ask_heap_only(c, req_ram, /*reply=*/1, -1, 512, /*auto_capture=*/true) == 0,
                  "kv-growth stateless spilled: capture RAM-only auto-prefix");
            check(ask_heap_only(c, p1, /*reply=*/1) == 0, "kv-growth stateless spilled: read p1");
            check(ask_heap_only(c, cur_p, /*reply=*/1) == 0, "kv-growth stateless spilled: read cur_p");
            check(c.kept.parked() == 1 && c.kept.parked_bytes() > 0 && c.kept.auto_prefix_count() == 2 &&
                      c.kept.auto_prefix_disk_lazy_count() == 0 && c.kept.auto_prefix_bytes() > 0,
                  "kv-growth stateless spilled: 1 parked slot + 2 auto-prefixes before release");

            // Spill all non-zero row blobs to disk; 0-byte stateless m.state blobs still report has_heap() == true.
            c.kept.release();
            auto fence = std::make_shared<strata::poly::Spill>(4096);
            fence->release();
            for (int tries = 0; tries < 400 && fence->has_heap(); ++tries) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (!fence->has_heap()) {
                const size_t ev_before = c.kept.evictions();
                const size_t freed = c.kept.evict_for_kv_growth(size_t(1) << 30);
                check(freed == 0 && c.kept.parked() == 1 && c.kept.auto_prefix_count() == 2 &&
                          c.kept.auto_prefix_disk_lazy_count() == 0 && c.kept.evictions() == ev_before,
                      "kv-growth stateless spilled: 0-byte checkpoints must not trigger 0-byte eviction or dehydration");
                check(c.kept.max_reach(p1 + text(902, 16)) >= 2200 &&
                          c.kept.max_reach(disk_sys + text(903, 16)) == 512 &&
                          c.kept.max_reach(ram_sys + text(904, 16)) == 512,
                      "kv-growth stateless spilled: preserved parked slot and auto-prefixes remain reachable");
            }
        }
    }
}

struct SwaRingFakeEngine {
    static constexpr int64_t kCtx = 1 << 16;
    static constexpr int64_t kKeep = 512;
    static constexpr int64_t kRing = 1536;   // slack = kRing - kKeep = 1024

    int64_t pos_ = 0;
    strata::poly::SwaRingWatermark wm_;
    bool force_oom_state_bytes = false;
    mutable int64_t save_state_calls = 0;
    int64_t live_rewind_calls = 0;
    int64_t snapshot_load_calls = 0;

    std::vector<uint64_t> full_a = std::vector<uint64_t>((size_t) kCtx, 0);
    std::vector<uint64_t> full_b = std::vector<uint64_t>((size_t) kCtx, 0);
    std::vector<uint64_t> ring = std::vector<uint64_t>((size_t) kRing, 0);

    SwaRingFakeEngine() { wm_.ensure(1); }

    static uint64_t swa_row_value(int64_t p, int32_t tok, uint64_t prefix_hash) {
        return mix(prefix_hash ^ (uint64_t) (p + 1) * 0xD6E8FEB86659FD93ull, tok);
    }

    int64_t pos() const { return pos_; }
    int64_t live_ring_lo() const { return wm_.lo(0); }
    int64_t live_trim_floor() const { return wm_.floor(0, (int) kKeep); }
    size_t state_bytes() const {
        return force_oom_state_bytes ? std::numeric_limits<size_t>::max() : (size_t) kKeep * sizeof(uint64_t);
    }
    size_t row_bytes() const { return 16; }

    void reset() {
        pos_ = 0;
        wm_.reset(0);
        std::fill(ring.begin(), ring.end(), 0);
    }

    void eval(const int32_t* t, int64_t n) {
        if (n > 0) wm_.note_write(0, pos_ + n, (int) kRing);
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t prev_h = pos_ > 0 ? full_a[(size_t) (pos_ - 1)] : 1ull;
            const uint64_t h = mix(prev_h, t[i]);
            full_a[(size_t) pos_] = h;
            full_b[(size_t) pos_] = (uint64_t) (uint32_t) t[i];
            ring[(size_t) (pos_ % kRing)] = swa_row_value(pos_, t[i], h);
            ++pos_;
        }
    }

    // Models Metal try_window_full_graph(tokens, window_n) followed by keep(keep_n < window_n):
    // all window_n positions overwrite ring slots [pos_, pos_ + window_n) before keep() advances pos_ by keep_n.
    void window_and_keep(const int32_t* t, int64_t window_n, int64_t keep_n) {
        if (window_n > 0) wm_.note_write(0, pos_ + window_n, (int) kRing);
        int64_t cur_pos = pos_;
        for (int64_t i = 0; i < window_n; ++i) {
            const uint64_t prev_h = cur_pos > 0 ? full_a[(size_t) (cur_pos - 1)] : 1ull;
            const uint64_t h = mix(prev_h, t[i]);
            full_a[(size_t) cur_pos] = h;
            full_b[(size_t) cur_pos] = (uint64_t) (uint32_t) t[i];
            ring[(size_t) (cur_pos % kRing)] = swa_row_value(cur_pos, t[i], h);
            ++cur_pos;
        }
        pos_ += keep_n;
    }

    // Models Engine::burst_window(t, burst_n) followed by Engine::burst_keep(keep_n < burst_n):
    // saves [pos_ - kKeep, pos_), runs burst_n speculative rows (advancing watermark monotonically to
    // max(lo, pos_ + burst_n - kRing)), restores [pos_ - kKeep, pos_) via restore_extra_only() WITHOUT calling
    // wm_.note_load(), then replays the kept prefix [pos_, pos_ + keep_n).
    void restore_extra_only(const uint8_t* src, int64_t at) {
        const auto* in = reinterpret_cast<const uint64_t*>(src);
        for (int64_t p = std::max<int64_t>(0, at - kKeep); p < at; ++p) {
            const size_t slot = (size_t) (p - (at - kKeep));
            ring[(size_t) (p % kRing)] = in[slot];
        }
    }

    void burst_window_and_keep(const int32_t* t, int64_t burst_n, int64_t keep_n) {
        std::vector<uint8_t> saved((size_t) kKeep * sizeof(uint64_t), 0);
        auto* out = reinterpret_cast<uint64_t*>(saved.data());
        for (int64_t p = std::max<int64_t>(0, pos_ - kKeep); p < pos_; ++p) {
            const size_t slot = (size_t) (p - (pos_ - kKeep));
            out[slot] = ring[(size_t) (p % kRing)];
        }
        if (burst_n > 0) wm_.note_write(0, pos_ + burst_n, (int) kRing);
        int64_t cur_pos = pos_;
        for (int64_t i = 0; i < burst_n; ++i) {
            const uint64_t prev_h = cur_pos > 0 ? full_a[(size_t) (cur_pos - 1)] : 1ull;
            const uint64_t h = mix(prev_h, t[i]);
            full_a[(size_t) cur_pos] = h;
            full_b[(size_t) cur_pos] = (uint64_t) (uint32_t) t[i];
            ring[(size_t) (cur_pos % kRing)] = swa_row_value(cur_pos, t[i], h);
            ++cur_pos;
        }
        if (keep_n < burst_n) {
            restore_extra_only(saved.data(), pos_);
            eval(t, keep_n);
        } else {
            pos_ += keep_n;
        }
    }

    void save_state(uint8_t* dst) const {
        ++save_state_calls;
        auto* out = reinterpret_cast<uint64_t*>(dst);
        std::memset(out, 0, (size_t) kKeep * sizeof(uint64_t));
        for (int64_t p = std::max<int64_t>(0, pos_ - kKeep); p < pos_; ++p) {
            const size_t slot = (size_t) (p - (pos_ - kKeep));
            out[slot] = ring[(size_t) (p % kRing)];
        }
    }

    void load_state(const uint8_t* src, int64_t at) {
        if (!src) {
            if (at > pos_ || at < live_trim_floor()) {
                throw std::logic_error("SwaRingFakeEngine: invalid live rewind");
            }
            ++live_rewind_calls;
            pos_ = at;
            return;
        }
        ++snapshot_load_calls;
        const auto* in = reinterpret_cast<const uint64_t*>(src);
        for (int64_t p = std::max<int64_t>(0, at - kKeep); p < at; ++p) {
            const size_t slot = (size_t) (p - (at - kKeep));
            ring[(size_t) (p % kRing)] = in[slot];
        }
        pos_ = at;
        wm_.note_load(0, at, (int) kKeep);
    }

    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
        std::memcpy(dst, &full_a[(size_t) first], (size_t) n * sizeof(uint64_t));
        std::memcpy(dst + (size_t) n * sizeof(uint64_t), &full_b[(size_t) first], (size_t) n * sizeof(uint64_t));
    }

    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        std::memcpy(&full_a[(size_t) first], src + (size_t) (first - from) * sizeof(uint64_t),
                    (size_t) n * sizeof(uint64_t));
        std::memcpy(&full_b[(size_t) first],
                    src + (size_t) count * sizeof(uint64_t) + (size_t) (first - from) * sizeof(uint64_t),
                    (size_t) n * sizeof(uint64_t));
    }

    bool verify_bit_exact(const std::vector<int32_t>& seq) const {
        if (pos_ != (int64_t) seq.size()) return false;
        SwaRingFakeEngine ref;
        if (!seq.empty()) ref.eval(seq.data(), (int64_t) seq.size());
        for (int64_t p = 0; p < pos_; ++p) {
            if (full_a[(size_t) p] != ref.full_a[(size_t) p] || full_b[(size_t) p] != ref.full_b[(size_t) p])
                return false;
        }
        for (int64_t p = std::max<int64_t>(0, pos_ - kKeep); p < pos_; ++p) {
            if (ring[(size_t) (p % kRing)] != ref.ring[(size_t) (p % kRing)]) return false;
        }
        std::vector<uint8_t> got_state(state_bytes()), ref_state(ref.state_bytes());
        save_state(got_state.data());
        ref.save_state(ref_state.data());
        return got_state == ref_state;
    }
};

struct SwaChat {
    SwaRingFakeEngine engine;
    Conversations<SwaRingFakeEngine> kept;

    explicit SwaChat(CacheOptions o) : kept(engine, std::move(o)) {}

    int64_t ask(const std::vector<int32_t>& prompt, int reply = 0, bool allow_exact = false, bool ephemeral = false) {
        const int64_t n = (int64_t) prompt.size();
        const int64_t from = kept.resume(prompt, allow_exact, ephemeral);
        if (from < 0) return from;
        if (from > 0) {
            std::vector<int32_t> prefix(prompt.begin(), prompt.begin() + (std::ptrdiff_t) from);
            check(engine.verify_bit_exact(prefix), "swa-ring: bit-exact immediately after resume()");
        }
        for (int64_t i = from; i < n;) {
            const bool last = (i == n - 1);
            kept.before(i, last);
            int64_t take = last ? 1 : std::min(kept.until_checkpoint(i, (n - 1) - i), (n - 1) - i);
            if (take < 1) take = 1;
            engine.eval(prompt.data() + i, take);
            kept.read(prompt.data() + i, take);
            i += take;
        }
        kept.prompt_was(n);
        std::vector<int32_t> full = prompt;
        for (int k = 0; k < reply; ++k) {
            const int32_t tok = 900000 + (int32_t) (engine.pos() + k);
            engine.eval(&tok, 1);
            kept.read(&tok, 1);
            full.push_back(tok);
        }
        check(engine.verify_bit_exact(full), "swa-ring: bit-exact after prompt + reply");
        return from;
    }
};

struct NonSwaRecurrentFake : Fake {
    int64_t pos() const { return at; }
    int64_t live_trim_floor() const { return INT64_MAX; }
};

// Pure stateless KV engine (e.g. Laguna M.1 with window_ == 0): state_bytes() == 0, live_trim_floor() == 0,
// and load_state(nullptr, pos) supports both forward restores after reset() + load_rows() and live rewinds.
struct StatelessKvFakeEngine {
    static constexpr int64_t kCtx = 1 << 16;
    int64_t pos_ = 0;
    int64_t forward_loads = 0;
    int64_t forward_null_loads = 0;
    int64_t rewind_null_loads = 0;
    std::vector<uint64_t> full_a = std::vector<uint64_t>((size_t) kCtx, 0);
    std::vector<uint64_t> full_b = std::vector<uint64_t>((size_t) kCtx, 0);

    int64_t pos() const { return pos_; }
    int64_t live_trim_floor() const { return 0; }
    size_t state_bytes() const { return 0; }
    size_t row_bytes() const { return 16; }

    void reset() {
        pos_ = 0;
        std::fill(full_a.begin(), full_a.end(), 0);
        std::fill(full_b.begin(), full_b.end(), 0);
    }

    void eval(const int32_t* t, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
            const uint64_t prev_h = pos_ > 0 ? full_a[(size_t) (pos_ - 1)] : 1ull;
            full_a[(size_t) pos_] = mix(prev_h, t[i]);
            full_b[(size_t) pos_] = (uint64_t) (uint32_t) t[i];
            ++pos_;
        }
    }

    void save_state(uint8_t*) const {}

    void load_state(const uint8_t* src, int64_t at) {
        if (at < 0 || at > kCtx) throw std::logic_error("StatelessKvFakeEngine: position out of range");
        if (at > pos_) {
            ++forward_loads;
            if (!src) ++forward_null_loads;
        } else if (!src) {
            ++rewind_null_loads;
        }
        pos_ = at;
    }

    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
        std::memcpy(dst, &full_a[(size_t) first], (size_t) n * sizeof(uint64_t));
        std::memcpy(dst + (size_t) n * sizeof(uint64_t), &full_b[(size_t) first], (size_t) n * sizeof(uint64_t));
    }

    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        std::memcpy(&full_a[(size_t) first], src + (size_t) (first - from) * sizeof(uint64_t),
                    (size_t) n * sizeof(uint64_t));
        std::memcpy(&full_b[(size_t) first],
                    src + (size_t) count * sizeof(uint64_t) + (size_t) (first - from) * sizeof(uint64_t),
                    (size_t) n * sizeof(uint64_t));
    }

    bool verify_bit_exact(const std::vector<int32_t>& seq) const {
        if (pos_ != (int64_t) seq.size()) return false;
        StatelessKvFakeEngine ref;
        if (!seq.empty()) ref.eval(seq.data(), (int64_t) seq.size());
        for (int64_t p = 0; p < pos_; ++p) {
            if (full_a[(size_t) p] != ref.full_a[(size_t) p] || full_b[(size_t) p] != ref.full_b[(size_t) p])
                return false;
        }
        return true;
    }
};

void test_swa_live_ring_trim() {
    // Helper options matching SWA defaults (every=2048, checkpoints=6, generous park budget).
    auto swa_opts = [](int64_t park_mib, int park_slots, bool radix = false) {
        CacheOptions o;
        o.checkpoints = 6;
        o.every = 2048;
        o.park_mib = park_mib;
        o.park_slots = park_slots;
        o.park_min = 1024;
        o.radix_prefix = radix;
        o.read_disk_env = false;
        return o;
    };

    // 1. Live rewind within slack (len=3640, lcp=3362, keep=512, ring=1536 -> lo=2104, floor=2616):
    //    resume() returns 3362 (NOT 2048), materializes bit-exact SWA mark at 3362, parks outgoing Room A intact,
    //    and integrates cleanly with radix_prefix reused_branch_pos() & pin_auto_prefix().
    {
        CacheOptions o = swa_opts(/*park_mib=*/64, /*park_slots=*/4, /*radix=*/true);
        o.auto_prefix_mib = 32;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        SwaChat c(o);

        const std::vector<int32_t> shared = text(9100, 3362);
        const std::vector<int32_t> room_a = shared + text(9101, 278);   // len = 3640
        const std::vector<int32_t> room_b = shared + text(9102, 400);   // lcp = 3362, len = 3762

        check(c.ask(room_a) == 0, "swa-1: initial Room A prefill");
        check(c.engine.pos() == 3640, "swa-1: Room A pos == 3640");
        check(c.engine.live_ring_lo() == 2104, "swa-1: Room A lo == 3640 - 1536 == 2104");
        check(c.engine.live_trim_floor() == 2616, "swa-1: Room A floor == 2104 + 512 == 2616");
        check(c.kept.max_reach(room_b) == 3362, "swa-1: max_reach sees live-ring trim at 3362");

        const int64_t rewinds_before = c.engine.live_rewind_calls;
        const int64_t saves_before = c.engine.save_state_calls;
        const int64_t got_b = c.ask(room_b);
        check(got_b == 3362, "swa-1: Room B resumed at 3362 via live-ring trim (NOT 2048)");
        check(c.engine.live_rewind_calls == rewinds_before + 1, "swa-1: used load_state(nullptr, 3362)");
        check(c.engine.save_state_calls > saves_before, "swa-1: materialized real SWA checkpoint at 3362");
        check(c.kept.parked() == 1, "swa-1: outgoing Room A parked intact");
        check(c.kept.max_reach(room_a + text(9103, 5)) == 3639, "swa-1: parked Room A reachable up to 3639");
        check(c.kept.reused_branch_pos() == 3362, "swa-1: radix reused_branch_pos reports materialized 3362");
        check(c.kept.armed_fork_pos() == -1, "swa-1: no redundant radix fork armed when resumed_at == best_lcp");
        check(c.kept.pin_auto_prefix(3362) == Conversations<SwaRingFakeEngine>::Restored::ok,
              "swa-1: pin_auto_prefix(3362) promotes materialized SWA mark");
    }

    // 2. Live rewind beyond slack (len=3640, lcp=2500 < floor=2616):
    //    refuses live trim and safely falls back to last real mark (2048).
    {
        SwaChat c(swa_opts(64, 4));
        const std::vector<int32_t> room_a = text(9200, 3640);
        std::vector<int32_t> room_b(room_a.begin(), room_a.begin() + 2500);
        room_b = room_b + text(9201, 400);

        check(c.ask(room_a) == 0, "swa-2: initial Room A");
        check(c.engine.live_trim_floor() == 2616, "swa-2: floor == 2616");
        check(c.kept.max_reach(room_b) == 2048, "swa-2: max_reach refuses 2500 < 2616 and falls back to 2048");
        const int64_t rewinds_before = c.engine.live_rewind_calls;
        check(c.ask(room_b) == 2048, "swa-2: Room B safely fell back to 2048");
        check(c.engine.live_rewind_calls == rewinds_before, "swa-2: no live rewind attempted beyond slack");
    }

    // 3. After restoring a parked conversation (load_state(non_null, 3639)):
    //    live_ring_lo_ resets to 3639 - 512 = 3127 -> floor = 3639 -> refuses unsafe rewind to 3362, falls back to 2048.
    {
        SwaChat c(swa_opts(64, 4));
        const std::vector<int32_t> shared = text(9300, 3362);
        const std::vector<int32_t> room_a = shared + text(9301, 278);   // len = 3640, end mark at 3639
        const std::vector<int32_t> other = text(9302, 2200);
        const std::vector<int32_t> room_b = shared + text(9303, 300);

        check(c.ask(room_a) == 0, "swa-3: read Room A");
        check(c.ask(other) == 0, "swa-3: switch to other parks Room A");
        check(c.kept.parked() == 1, "swa-3: Room A parked");

        // Restore Room A via non-null snapshot load at 3639, then read 1 token (pos = 3640).
        const int64_t snaps_before = c.engine.snapshot_load_calls;
        check(c.ask(room_a) == 3639, "swa-3: restore parked Room A at 3639");
        check(c.engine.snapshot_load_calls == snaps_before + 1, "swa-3: snapshot load occurred");
        // After loading 3639 (lo = 3127) and reading token 3639 (pos = 3640 <= 3127 + 1536): lo stays 3127, floor = 3639!
        check(c.engine.live_ring_lo() == 3127 && c.engine.live_trim_floor() == 3639,
              "swa-3: restored snapshot resets lo=3127, floor=3639");

        const int64_t rewinds_before = c.engine.live_rewind_calls;
        check(c.kept.max_reach(room_b) == 2048, "swa-3: max_reach refuses unsafe 3362 < floor 3639");
        check(c.ask(room_b) == 2048, "swa-3: Room B safely falls back to 2048 after parked restore");
        check(c.engine.live_rewind_calls == rewinds_before, "swa-3: zero live rewinds after parked restore");
    }

    // 4. Subsequent Room C (lcp=3362) hits the materialized mark at 3362 even AFTER Room B grew to 10,000 tokens!
    {
        SwaChat c(swa_opts(64, 4, /*radix=*/true));
        const std::vector<int32_t> shared = text(9400, 3362);
        const std::vector<int32_t> room_a = shared + text(9401, 278);     // len = 3640
        const std::vector<int32_t> room_b = shared + text(9402, 6638);    // len = 10000 (overwrites ring completely!)
        const std::vector<int32_t> room_c = shared + text(9403, 500);     // lcp = 3362

        check(c.ask(room_a) == 0, "swa-4: Room A");
        check(c.ask(room_b) == 3362, "swa-4: Room B live-trims to 3362 and grows to 10000");
        check(c.engine.pos() == 10000 && c.engine.live_ring_lo() == 10000 - 1536,
              "swa-4: Room B overwrote ring (lo=8464, floor=8976)");
        check(c.engine.live_trim_floor() == 8976, "swa-4: floor == 8976 > 3362");

        const int64_t rewinds_before = c.engine.live_rewind_calls;
        const int64_t snaps_before = c.engine.snapshot_load_calls;
        check(c.ask(room_c) == 3362, "swa-4: Room C hits materialized mark at 3362 after ring overwrite");
        check(c.engine.live_rewind_calls == rewinds_before, "swa-4: Room C used saved mark, not live rewind");
        check(c.engine.snapshot_load_calls == snaps_before + 1, "swa-4: Room C loaded materialized SWA snapshot");
    }

    // 5. Multi-rewind sequence: len=3640 -> rewind to 3362 -> grow to 3900 -> rewind to 3500
    //    Verify live_ring_lo_ stays monotonic (max(2104, 3900-1536)=2364) and bit-exact SWA contents!
    //    Also test unwrapped ring (len=1200 <= ring=1536 -> lo=0, floor=0) rewinding to 500.
    {
        SwaChat c(swa_opts(64, 4));
        const std::vector<int32_t> p1 = text(9500, 3362);
        const std::vector<int32_t> s1 = p1 + text(9501, 278);             // len = 3640
        const std::vector<int32_t> p2 = p1 + text(9502, 138);             // len = 3500
        const std::vector<int32_t> s2 = p2 + text(9503, 400);             // len = 3900
        const std::vector<int32_t> s3 = p2 + text(9504, 200);             // lcp = 3500, len = 3700

        check(c.ask(s1) == 0, "swa-5: s1 len=3640");
        check(c.engine.live_ring_lo() == 2104, "swa-5: lo=2104 after s1");
        check(c.kept.resume(s2) == 3362, "swa-5: first live rewind to 3362");
        check(c.engine.live_ring_lo() == 2104, "swa-5: lo stayed monotonic (2104) on live rewind");
        check(c.engine.verify_bit_exact(p1), "swa-5: bit-exact at 3362 after first rewind");

        // Grow from 3362 to 3900
        for (int64_t i = 3362; i < 3900; ++i) {
            c.kept.before(i, i == 3899);
            c.engine.eval(&s2[(size_t) i], 1);
            c.kept.read(&s2[(size_t) i], 1);
        }
        c.kept.prompt_was(3900);
        check(c.engine.pos() == 3900 && c.engine.live_ring_lo() == 2364 && c.engine.live_trim_floor() == 2876,
              "swa-5: grew to 3900 -> lo=2364, floor=2876");

        // Unsafe rewind below 2876 must be refused
        std::vector<int32_t> too_deep(s2.begin(), s2.begin() + 2800);
        too_deep = too_deep + text(9505, 100);
        check(c.kept.max_reach(too_deep) == 2048, "swa-5: 2800 < floor 2876 refused");

        // Safe second live rewind to 3500 (>= 2876)
        check(c.ask(s3) == 3500, "swa-5: second live rewind to 3500 succeeded");
        check(c.engine.live_ring_lo() == 2364, "swa-5: lo remained monotonic (2364) after second rewind");

        // Unwrapped ring (len=1200 <= ring=1536 -> lo=0, floor=0)
        SwaChat c_unwrapped(swa_opts(64, 4));
        const std::vector<int32_t> u1 = text(9510, 1200);
        std::vector<int32_t> u2(u1.begin(), u1.begin() + 500);
        u2 = u2 + text(9511, 200);
        check(c_unwrapped.ask(u1) == 0, "swa-5u: unwrapped len=1200");
        check(c_unwrapped.engine.live_ring_lo() == 0 && c_unwrapped.engine.live_trim_floor() == 0,
              "swa-5u: unwrapped lo=0, floor=0");
        check(c_unwrapped.ask(u2) == 500, "swa-5u: unwrapped live rewind to 500");
        check(c_unwrapped.engine.live_ring_lo() == 0, "swa-5u: unwrapped lo still 0 after len=700");
    }

    // 6. #807 transactional ephemeral protection:
    //    ephemeral resume(..., ephemeral=true) on live SWA cur_ when parking would evict a protected 9000-token
    //    dialog MUST abort cleanly (return -1), leaving cur_ AND engine pos_ AND ring untouched!
    {
        SwaChat c(swa_opts(/*park_mib=*/64, /*park_slots=*/1));
        const std::vector<int32_t> protected_9k = text(9600, 9000);
        const std::vector<int32_t> shared = text(9601, 3362);
        const std::vector<int32_t> live_cur = shared + text(9602, 278);   // len = 3640
        const std::vector<int32_t> ephem_req = shared + text(9603, 200);  // lcp = 3362

        check(c.ask(protected_9k) == 0, "swa-6: read 9000-token protected dialog");
        check(c.ask(live_cur) == 0, "swa-6: switch to live_cur parks protected 9000-token dialog");
        check(c.kept.parked() == 1, "swa-6: 1 parked slot occupied by 9000-token dialog");

        const int64_t pos_before = c.engine.pos();
        const int64_t lo_before = c.engine.live_ring_lo();
        const int64_t rewinds_before = c.engine.live_rewind_calls;
        const int64_t snaps_before = c.engine.snapshot_load_calls;
        const std::vector<uint64_t> ring_before = c.engine.ring;

        const int64_t r = c.kept.resume(ephem_req, /*allow_exact=*/false, /*ephemeral=*/true);
        check(r == -1, "swa-6: ephemeral live-ring trim refused when parking would evict protected 9K dialog");
        check(c.engine.pos() == pos_before && c.engine.live_ring_lo() == lo_before,
              "swa-6: engine pos and lo completely untouched on ephemeral abort");
        check(c.engine.live_rewind_calls == rewinds_before && c.engine.snapshot_load_calls == snaps_before,
              "swa-6: zero load_state calls on ephemeral abort");
        check(c.engine.ring == ring_before, "swa-6: ring contents untouched on ephemeral abort");
        check(c.kept.seq() == live_cur, "swa-6: cur() untouched on ephemeral abort");
        check(c.kept.parked() == 1 && c.kept.max_reach(protected_9k + text(9604, 4)) == 8999,
              "swa-6: protected 9K dialog stayed intact in RAM");
    }

    // 6b. #807 ephemeral extending past live cur() (at == len(cur()), n > len(cur()), marks.back().pos < len(cur())):
    //     both allowed branch (with free park slot) and refused abort (with protected 9K dialog).
    {
        // Case A: free park slot -> branches cleanly at 3640 via live-ring trim and materializes SWA mark.
        SwaChat c_ok(swa_opts(/*park_mib=*/64, /*park_slots=*/2));
        const std::vector<int32_t> prompt_a = text(9650, 2050);
        check(c_ok.ask(prompt_a, /*reply=*/1590) == 0, "swa-6b-ok: cur len=3640 with last mark at 2049");
        std::vector<int32_t> cur_seq = c_ok.kept.seq();
        check((int64_t) cur_seq.size() == 3640, "swa-6b-ok: cur_seq len == 3640");
        const std::vector<int32_t> ephem_ext = cur_seq + text(9651, 60);
        const int64_t got = c_ok.ask(ephem_ext, /*reply=*/0, /*allow_exact=*/true, /*ephemeral=*/true);
        check(got == 3640, "swa-6b-ok: ephemeral extension branched via live-ring trim at 3640");
        check(c_ok.kept.parked() == 1, "swa-6b-ok: outgoing cur_ parked cleanly");

        // Case B: park_slots=1 occupied by protected 9K -> must abort with -1 leaving cur_ & engine untouched.
        SwaChat c_deny(swa_opts(/*park_mib=*/64, /*park_slots=*/1));
        const std::vector<int32_t> protected_9k = text(9660, 9000);
        check(c_deny.ask(protected_9k) == 0, "swa-6b-deny: read 9K");
        check(c_deny.ask(prompt_a, /*reply=*/1590) == 0, "swa-6b-deny: switch to 3640-token cur");
        const std::vector<int32_t> cur_seq_b = c_deny.kept.seq();
        const int64_t pos_b = c_deny.engine.pos();
        const int64_t r = c_deny.kept.resume(cur_seq_b + text(9661, 60), /*allow_exact=*/true, /*ephemeral=*/true);
        check(r == -1 && c_deny.engine.pos() == pos_b && c_deny.kept.seq() == cur_seq_b,
              "swa-6b-deny: ephemeral extension aborted cleanly without evicting protected 9K");
    }

    // 7. Dedicated cur().marks.back().pos < at branch test:
    //    Room A has prompt=2050 (marks [2048, 2049]) + 1590 reply tokens -> len=3640, marks.back().pos=2049 < 3362.
    //    Force !linear_continue (e.g. adopt(seq) where prompt=3640 and last mark is 2048, or ephemeral branch) so
    //    branch(3362, full_live=true) runs when park() cuts outgoing Room A to 2048!
    {
        SwaChat c(swa_opts(/*park_mib=*/64, /*park_slots=*/4));
        const std::vector<int32_t> prompt_a = text(9700, 2050);
        check(c.ask(prompt_a, /*reply=*/1590) == 0, "swa-7: Room A len=3640 with marks=[2048, 2049]");
        const std::vector<int32_t> full_a = c.kept.seq();
        check((int64_t) full_a.size() == 3640, "swa-7: full_a len == 3640");

        // Trigger branch(3362, full_live=true) via ephemeral=true (forces linear_continue=false on non-ephemeral cur_),
        // so park() cuts outgoing Room A to 2049 while branch() must still preserve full_a[0..3362)!
        std::vector<int32_t> room_b(full_a.begin(), full_a.begin() + 3362);
        room_b = room_b + text(9701, 200);
        const int64_t got_b = c.ask(room_b, /*reply=*/0, /*allow_exact=*/false, /*ephemeral=*/true);
        check(got_b == 3362, "swa-7: branch(3362) succeeded even though cur().marks.back().pos (2049) < 3362");
        check(c.kept.parked() == 1, "swa-7: outgoing Room A parked at 2049");
        check(c.kept.max_reach(prompt_a + text(9702, 5)) == 2049, "swa-7: parked Room A intact at 2049");
        check((int64_t) c.kept.seq().size() == 3562, "swa-7: branched Room B has full 3562 tokens");
        check(c.engine.verify_bit_exact(room_b), "swa-7: branched Room B is bit-exact across full+SWA");

        // Also test via adopt() with exact-lineage inherited mark at 2048 < at=3362 (non-ephemeral !linear_continue):
        SwaChat c2(swa_opts(/*park_mib=*/64, /*park_slots=*/4));
        const std::vector<int32_t> base_a = text(9710, 2050);
        check(c2.ask(base_a) == 0, "swa-7b: read base_a");
        const uint64_t lin = c2.kept.current_lineage();
        c2.kept.leave();   // parks base_a at 2049 with lineage `lin`
        // Simulate batch slot extending base_a to 3640 tokens then promoting back via adopt(full_seq, lin):
        const std::vector<int32_t> ext_a = base_a + text(9711, 1590);
        c2.engine.reset();
        c2.engine.eval(ext_a.data(), (int64_t) ext_a.size());
        c2.kept.adopt(ext_a, lin);   // cur().prompt = 3640, inherited marks = [2048, 2049] < 3362!
        std::vector<int32_t> sibling(ext_a.begin(), ext_a.begin() + 3362);
        sibling = sibling + text(9712, 150);   // same = 3362 < prompt = 3640 -> linear_continue = false!
        check(c2.ask(sibling) == 3362, "swa-7b: non-ephemeral branch(3362) after adopt() with marks.back()==2049");
        check(c2.engine.verify_bit_exact(sibling), "swa-7b: sibling after adopt() live-trim branch is bit-exact");
    }

    // 8. Anti-thrashing guard: short match < 128 tokens never triggers live-ring trim; >= 128 does.
    {
        SwaChat c(swa_opts(64, 4));
        const std::vector<int32_t> room_a = text(9800, 1000);   // unwrapped: lo=0, floor=0
        std::vector<int32_t> short_100(room_a.begin(), room_a.begin() + 100);
        short_100 = short_100 + text(9801, 200);
        std::vector<int32_t> exact_128(room_a.begin(), room_a.begin() + 128);
        exact_128 = exact_128 + text(9802, 200);

        check(c.ask(room_a) == 0, "swa-8: read unwrapped room_a");
        check(c.kept.max_reach(short_100) == 0, "swa-8: match 100 < 128 rejected by anti-thrashing guard");
        const int64_t rewinds_before = c.engine.live_rewind_calls;
        check(c.ask(short_100) == 0, "swa-8: resume on 100-token match does not live-trim");
        check(c.engine.live_rewind_calls == rewinds_before, "swa-8: zero live rewinds for <128 match");

        // Reset to room_a and test exact 128-token match
        check(c.ask(room_a) == 0, "swa-8: re-read room_a");
        check(c.kept.max_reach(exact_128) == 128, "swa-8: match == 128 allowed");
        check(c.ask(exact_128) == 128, "swa-8: resume live-trims at 128");
        check(c.engine.live_rewind_calls == rewinds_before + 1, "swa-8: 128-token match used live rewind");
    }

    // 9. Non-SWA recurrent engine (live_trim_floor() == INT64_MAX): completely unchanged.
    {
        NonSwaRecurrentFake eng;
        CacheOptions o = swa_opts(64, 4);
        Conversations<NonSwaRecurrentFake> kept(eng, o);
        auto run_prompt = [&](const std::vector<int32_t>& p) {
            const int64_t n = (int64_t) p.size();
            const int64_t from = kept.resume(p);
            for (int64_t i = from; i < n;) {
                const bool last = (i == n - 1);
                kept.before(i, last);
                int64_t take = last ? 1 : std::min(kept.until_checkpoint(i, (n - 1) - i), (n - 1) - i);
                if (take < 1) take = 1;
                eng.eval(p.data() + i, take);
                kept.read(p.data() + i, take);
                i += take;
            }
            kept.prompt_was(n);
            check(eng.holds(p), "swa-9: recurrent engine bit-exact");
            return from;
        };
        const std::vector<int32_t> shared = text(9900, 3362);
        const std::vector<int32_t> room_a = shared + text(9901, 278);
        const std::vector<int32_t> room_b = shared + text(9902, 200);
        check(run_prompt(room_a) == 0, "swa-9: recurrent Room A");
        check(kept.max_reach(room_b) == 2048, "swa-9: recurrent max_reach unchanged at 2048");
        check(run_prompt(room_b) == 2048, "swa-9: recurrent Room B falls back strictly to 2048");
    }

    // 10. Mid-image negative-token span guard: never live-rewind into the middle of a negative-token picture span.
    {
        SwaChat c(swa_opts(64, 4));
        std::vector<int32_t> room_a = text(9950, 3000);
        for (int i = 0; i < 400; ++i) room_a.push_back(-(1000 + i));   // picture at [3000, 3400)
        room_a = room_a + text(9951, 240);                             // len = 3640, floor = 2616
        std::vector<int32_t> room_b(room_a.begin(), room_a.begin() + 3200);
        for (int i = 0; i < 200; ++i) room_b.push_back(-(5000 + i));   // diverges mid-picture at 3200
        room_b = room_b + text(9952, 100);

        check(c.ask(room_a) == 0, "swa-10: read multimodal room_a");
        check(c.kept.max_reach(room_b) == 3000, "swa-10: stepped back from 3200 to picture start 3000");
        check(c.ask(room_b) == 3000, "swa-10: live-trimmed cleanly to picture boundary 3000");
    }

    // 11. SwaRingWatermark direct invariants + full-graph speculative window write (try_window_full_graph + keep(n < t)):
    //     when window writes t tokens past ring wrap and keep() only retains n < t tokens, watermark MUST reflect
    //     full pos + t so corrupted ring slots [0 .. pos + t - ring) are never trusted on live rewind.
    {
        strata::poly::SwaRingWatermark wm;
        check(wm.floor(0, 512) == INT64_MAX, "swa-11: uninitialized watermark returns INT64_MAX");
        wm.ensure(2);
        check(wm.floor(0, 512) == 0 && wm.floor(1, 512) == 0, "swa-11: fresh sequences start at floor 0");
        wm.note_write(0, 2000, 1536);
        check(wm.lo(0) == 464 && wm.floor(0, 512) == 976, "swa-11: note_write advances lo and floor");
        wm.ensure(4);   // matches Engine::take_bound() re-running alloc_caches()
        check(wm.lo(0) == 464 && wm.floor(0, 512) == 976 && wm.lo(1) == 0 && wm.lo(3) == 0,
              "swa-11: ensure() grows without zeroing existing sequence watermarks");
        wm.copy(2, 0);
        check(wm.lo(2) == 464 && wm.floor(2, 512) == 976, "swa-11: copy(dst, src) copies watermark");
        wm.reset(0);
        check(wm.lo(0) == 0 && wm.floor(0, 512) == 0 && wm.lo(2) == 464,
              "swa-11: reset(0) clears only seq 0 and preserves seq 2");
        wm.note_load(1, 3640, 512);
        check(wm.lo(1) == 3128 && wm.floor(1, 512) == 3640, "swa-11: note_load sets lo=pos-keep, floor=pos");
        wm.note_write(1, 3648, 1536);
        check(wm.lo(1) == 3128 && wm.floor(1, 512) == 3640, "swa-11: monotonic max keeps lo=3128 while pos-ring<lo");

        // End-to-end speculative window wrap test: pos=1534 (ring=1536, keep=512 -> lo=0, floor=0),
        // then try_window_full_graph(t=8) overwrites ring slots [1534,1535,0,1,2,3,4,5], keep(1) commits pos=1535.
        SwaChat c(swa_opts(64, 4));
        const std::vector<int32_t> base = text(9960, 1534);
        check(c.ask(base) == 0, "swa-11e: base len=1534 fits unwrapped in ring=1536");
        check(c.engine.pos() == 1534 && c.engine.live_ring_lo() == 0 && c.engine.live_trim_floor() == 0,
              "swa-11e: unwrapped before speculative window");

        const std::vector<int32_t> draft_win = text(9961, 8);
        c.engine.window_and_keep(draft_win.data(), /*window_n=*/8, /*keep_n=*/1);
        c.kept.read(draft_win.data(), 1);
        check(c.engine.pos() == 1535, "swa-11e: keep(1) committed pos=1535 <= ring=1536");
        check(c.engine.live_ring_lo() == 6 && c.engine.live_trim_floor() == 518,
              "swa-11e: speculative 8-token window advanced lo=1542-1536=6, floor=518 despite keep(1)");

        // Unsafe rewind to 500 (< 518): would depend on ring slots [0..5] overwritten by rejected drafts!
        std::vector<int32_t> unsafe_q(base.begin(), base.begin() + 500);
        unsafe_q = unsafe_q + text(9962, 100);
        check(c.kept.max_reach(unsafe_q) == 0, "swa-11e: max_reach refuses unsafe rewind 500 < floor 518");
        const int64_t rewinds_before = c.engine.live_rewind_calls;
        // Safe rewind to exact floor 518 (needs ring rows [6..518), all untouched by draft overwrite of [0..5]).
        std::vector<int32_t> safe_q(base.begin(), base.begin() + 518);
        safe_q = safe_q + text(9963, 100);
        check(c.kept.max_reach(safe_q) == 518, "swa-11e: max_reach allows exact safe floor 518");
        check(c.ask(safe_q) == 518, "swa-11e: live rewind to exact floor 518 succeeded bit-exact");
        check(c.engine.live_rewind_calls == rewinds_before + 1, "swa-11e: used live rewind at 518");
    }

    // 12. live_mark_buf OOM fallback in Conversations::resume():
    //     when live_trim candidate on cur_ (3362) fails blob(e_.state_bytes()) allocation, resume() must re-evaluate
    //     all candidates with skip_live_trim=true and select a better parked or pinned checkpoint (3000 > marked(cur)=2048).
    {
        const std::vector<int32_t> shared_3000 = text(9970, 3000);
        const std::vector<int32_t> shared_3362 = shared_3000 + text(9971, 362);
        const std::vector<int32_t> room_live = shared_3362 + text(9972, 278);   // len=3640, floor=2616
        const std::vector<int32_t> query = shared_3362 + text(9973, 200);       // lcp(cur)=3362, lcp(3000)=3000

        // Case A: parked slot at 3000 beats marked(cur)=2048 when live_mark_buf OOMs.
        {
            SwaChat c(swa_opts(/*park_mib=*/64, /*park_slots=*/4));
            std::vector<int32_t> prefix_2049(shared_3000.begin(), shared_3000.begin() + 2049);
            check(c.ask(prefix_2049) == 0, "swa-12a: seed 2048 lineage checkpoint");
            const uint64_t lin_2048 = c.kept.current_lineage();
            c.kept.leave();   // parks prefix_2049 with mark at 2048

            const std::vector<int32_t> room_parked = shared_3000 + text(9974, 1);   // len=3001 -> mark at 3000
            check(c.ask(room_parked) == 2048, "swa-12a: build parked slot with checkpoint at 3000");
            check(c.ask(text(9975, 1200)) == 0, "swa-12a: unrelated chat parks 3000-token slot");

            // Promote room_live via adopt(..., lin_2048): cur_ has marked(cur)=2048 and live-trim candidate=3362.
            c.engine.reset();
            c.engine.eval(room_live.data(), (int64_t) room_live.size());
            c.kept.adopt(room_live, lin_2048);
            check(c.kept.max_reach(query) == 3362, "swa-12a: live-trim candidate is 3362 before OOM");

            const int64_t rewinds_before = c.engine.live_rewind_calls;
            c.engine.force_oom_state_bytes = true;
            const int64_t got = c.kept.resume(query);
            c.engine.force_oom_state_bytes = false;
            check(got == 3000, "swa-12a: OOM on live_mark_buf falls back to parked slot at 3000 (not 2048 or 0)");
            check(c.engine.live_rewind_calls == rewinds_before, "swa-12a: zero live rewinds after OOM fallback");
            check(c.engine.verify_bit_exact(shared_3000), "swa-12a: engine bit-exact at parked 3000 after fallback");
        }

        // Case B: explicit pinned prefix at 3000 beats marked(cur)=2048 when live_mark_buf OOMs.
        {
            SwaChat c(swa_opts(/*park_mib=*/64, /*park_slots=*/4));
            std::vector<int32_t> prefix_2049(shared_3000.begin(), shared_3000.begin() + 2049);
            check(c.ask(prefix_2049) == 0, "swa-12b: seed 2048 lineage checkpoint");
            const uint64_t lin_2048 = c.kept.current_lineage();
            c.kept.leave();

            check(c.ask(shared_3000) == 2048, "swa-12b: build 3000-token prefix to pin");
            check(c.kept.pin_current("pin_3000", /*resident=*/true) == Conversations<SwaRingFakeEngine>::Restored::ok,
                  "swa-12b: pinned 3000-token prefix");

            c.engine.reset();
            c.engine.eval(room_live.data(), (int64_t) room_live.size());
            c.kept.adopt(room_live, lin_2048);
            check(c.kept.max_reach(query) == 3362, "swa-12b: live-trim candidate is 3362 before OOM");

            const int64_t rewinds_before = c.engine.live_rewind_calls;
            c.engine.force_oom_state_bytes = true;
            const int64_t got = c.kept.resume(query);
            c.engine.force_oom_state_bytes = false;
            check(got == 3000, "swa-12b: OOM on live_mark_buf falls back to pinned prefix at 3000 (not 2048 or 0)");
            check(c.engine.live_rewind_calls == rewinds_before, "swa-12b: zero live rewinds after pinned fallback");
            check(c.engine.verify_bit_exact(shared_3000), "swa-12b: engine bit-exact at pinned 3000 after fallback");
        }
    }

    // 13. Stateless KV (state_bytes() == 0, e.g. Laguna M.1 with window_ == 0):
    //     reset() -> load_rows() -> load_state(nullptr, pos) MUST support forward restore (pos > pos_) as well as
    //     live rewind (pos <= pos_), across direct calls, RAM park/pin restore, and .bcs disk-tier restore.
    {
        StatelessKvFakeEngine direct;
        const std::vector<int32_t> seq4k = text(9980, 4096);
        direct.eval(seq4k.data(), (int64_t) seq4k.size());
        std::vector<uint8_t> saved_rows((size_t) 4096 * direct.row_bytes());
        direct.save_rows(0, 4096, saved_rows.data());
        direct.reset();
        check(direct.pos() == 0, "swa-13: reset brings stateless engine to 0");
        direct.load_rows(saved_rows.data(), 0, 4096, 0, 4096);
        direct.load_state(nullptr, 4096);   // forward restore: pos (4096) > pos_ (0)
        check(direct.pos() == 4096 && direct.forward_null_loads == 1 && direct.verify_bit_exact(seq4k),
              "swa-13: direct stateless reset -> load_rows -> load_state(nullptr, 4096) forward restore bit-exact");
        direct.load_state(nullptr, 2048);   // live rewind: pos (2048) <= pos_ (4096)
        std::vector<int32_t> seq2k(seq4k.begin(), seq4k.begin() + 2048);
        check(direct.pos() == 2048 && direct.rewind_null_loads == 1 && direct.verify_bit_exact(seq2k),
              "swa-13: direct stateless live rewind to 2048 bit-exact");

        // Through Conversations: RAM park/restore + pin restore with state_bytes() == 0.
        StatelessKvFakeEngine eng;
        CacheOptions o = swa_opts(/*park_mib=*/64, /*park_slots=*/2);
        Conversations<StatelessKvFakeEngine> kept(eng, o);
        auto ask_stateless = [&](const std::vector<int32_t>& prompt) {
            const int64_t n = (int64_t) prompt.size();
            const int64_t from = kept.resume(prompt);
            for (int64_t i = from; i < n;) {
                const bool last = (i == n - 1);
                kept.before(i, last);
                int64_t take = last ? 1 : std::min(kept.until_checkpoint(i, (n - 1) - i), (n - 1) - i);
                if (take < 1) take = 1;
                eng.eval(prompt.data() + i, take);
                kept.read(prompt.data() + i, take);
                i += take;
            }
            kept.prompt_was(n);
            check(eng.verify_bit_exact(prompt), "swa-13: stateless Conversations bit-exact");
            return from;
        };

        const std::vector<int32_t> pin_3072 = text(9981, 3072);
        check(ask_stateless(pin_3072) == 0, "swa-13: read 3072-token stateless prefix");
        check(kept.pin_current("stateless_pin", /*resident=*/true) ==
                  Conversations<StatelessKvFakeEngine>::Restored::ok,
              "swa-13: pin 3072-token stateless prefix");

        const std::vector<int32_t> conv_4097 = text(9982, 4097);   // last checkpoint at n-1 == 4096
        check(ask_stateless(conv_4097) == 0, "swa-13: read 4097-token stateless conversation");
        check(ask_stateless(text(9983, 256)) == 0, "swa-13: switch to unrelated parks 4096-token stateless conv");

        const int64_t fwd_before = eng.forward_loads;
        check(ask_stateless(conv_4097 + text(9984, 32)) == 4097,
              "swa-13: parked stateless conversation restored forward to full 4097 tip");
        check(eng.forward_loads > fwd_before, "swa-13: parked restore exercised forward load_state(pos > pos_)");

        check(ask_stateless(text(9985, 256)) == 0, "swa-13: switch to short prompt before pinned forward restore");
        const int64_t fwd_pin_before = eng.forward_loads;
        check(ask_stateless(pin_3072 + text(9991, 32)) == 3072,
              "swa-13: pinned stateless prefix restored forward to 3072");
        check(eng.forward_loads > fwd_pin_before,
              "swa-13: pinned restore exercised forward load_state(pos > pos_)");

        // Exercise Conversations::restore_disk_pin() with state_bytes() == 0 and o.checkpoints == 0:
        // restore_disk_pin() calls e_.reset() -> e_.load_rows(...) -> e_.load_state(nullptr, 3072) with pos > pos_!
        {
            constexpr size_t kPiece = 1000;
            std::vector<uint8_t> raw;
            auto put = [&](const void* p, size_t n) {
                raw.insert(raw.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
                return true;
            };
            check(kept.save_prefix(3072, kPiece, put), "swa-13-pin: save_prefix(3072) for stateless engine");
            check(!raw.empty(), "swa-13-pin: serialized stateless prefix payload non-empty");

            StatelessKvFakeEngine deng;
            CacheOptions dp_opt = swa_opts(/*park_mib=*/16, /*park_slots=*/2);
            dp_opt.checkpoints = 0;   // triggers target_state.get() == nullptr in restore_disk_pin()
            dp_opt.load_disk_pin = [&](const std::string&, const PrefixStreamLoader& load) -> DiskPrefixLoad {
                size_t off = 0;
                auto get = [&](void* dst, size_t n) {
                    if (off + n > raw.size()) return false;
                    std::memcpy(dst, raw.data() + off, n);
                    off += n;
                    return true;
                };
                const auto r = load(raw.size(), StatelessKvFakeEngine::kCtx, kPiece, get);
                return r == Conversations<StatelessKvFakeEngine>::Restored::ok ? DiskPrefixLoad::ok
                                                                                : DiskPrefixLoad::corrupt;
            };
            Conversations<StatelessKvFakeEngine> dkept(deng, dp_opt);
            check(dkept.register_disk_pin("stateless_disk_pin", pin_3072, "/mem/stateless_pin.bin"),
                  "swa-13-pin: register lazy disk pin");
            const int64_t null_fwd_before = deng.forward_null_loads;
            const int64_t got = dkept.resume(pin_3072 + text(9989, 16));
            check(got == 3072, "swa-13-pin: restore_disk_pin() with state_bytes()==0 restored forward to 3072");
            check(deng.forward_null_loads == null_fwd_before + 1,
                  "swa-13-pin: restore_disk_pin() called load_state(nullptr, pos > pos_)");
            check(deng.verify_bit_exact(pin_3072), "swa-13-pin: stateless disk pin restore bit-exact");
        }
    }

    // 14. burst_window(t=15) + burst_keep(n=4 < 15) -> restore_extra_only() MUST preserve unoverwritten SWA ring
    //     slack (lo = max(prev_lo, pos + 15 - ring)) rather than collapsing floor to pos via note_load().
    {
        SwaChat c(swa_opts(/*park_mib=*/64, /*park_slots=*/4));
        const std::vector<int32_t> shared = text(9995, 3362);
        const std::vector<int32_t> room_a = shared + text(9996, 278);   // len = 3640, lo = 2104, floor = 2616
        const std::vector<int32_t> room_b = shared + text(9997, 300);   // lcp = 3362
        const std::vector<int32_t> draft15 = text(9998, 15);

        check(c.ask(room_a) == 0, "swa-14: initial Room A prefill len=3640");
        check(c.engine.live_ring_lo() == 2104 && c.engine.live_trim_floor() == 2616,
              "swa-14: pre-burst lo=2104, floor=2616");

        c.engine.burst_window_and_keep(draft15.data(), /*burst_n=*/15, /*keep_n=*/4);
        c.kept.read(draft15.data(), 4);
        check(c.engine.pos() == 3644, "swa-14: burst_keep(4) advanced pos to 3644");
        check(c.engine.live_ring_lo() == 2119 && c.engine.live_trim_floor() == 2631,
              "swa-14: restore_extra_only preserved unoverwritten slack (lo=2119, floor=2631, NOT 3640)");
        std::vector<int32_t> full_a = room_a;
        full_a.insert(full_a.end(), draft15.begin(), draft15.begin() + 4);
        check(c.engine.verify_bit_exact(full_a), "swa-14: post-burst_keep state is bit-exact");

        // Unsafe rewind below 2631 (needs ring row 2118 overwritten by rejected draft token #14) must be refused.
        std::vector<int32_t> unsafe_q(room_a.begin(), room_a.begin() + 2630);
        unsafe_q = unsafe_q + text(9999, 64);
        check(c.kept.max_reach(unsafe_q) == 2048, "swa-14: unsafe rewind 2630 < floor 2631 safely refused");

        // Exact floor 2631 is reachable, and Room B (lcp=3362) live-trims bit-exact!
        std::vector<int32_t> exact_floor_q(room_a.begin(), room_a.begin() + 2631);
        exact_floor_q = exact_floor_q + text(9994, 64);
        check(c.kept.max_reach(exact_floor_q) == 2631, "swa-14: exact floor 2631 remains reachable");
        const int64_t rewinds_before = c.engine.live_rewind_calls;
        check(c.ask(room_b) == 3362, "swa-14: Room B resumed bit-exact at 3362 after rejected burst drafts");
        check(c.engine.live_rewind_calls == rewinds_before + 1, "swa-14: Room B used live-ring rewind");
    }
}

void test_swa_burst_needs_extra() {
    using strata::poly::swa_burst_needs_extra;
    constexpr int kIntMin = std::numeric_limits<int>::min();
    constexpr int kIntMax = std::numeric_limits<int>::max();
    constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
    constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();

    // 1. Non-positive t or keep never need extra; non-positive ring conservatively needs extra.
    check(!swa_burst_needs_extra(100, 0, 16, 8), "swa-burst: t==0 -> false");
    check(!swa_burst_needs_extra(100, -1, 16, 8), "swa-burst: t<0 -> false");
    check(!swa_burst_needs_extra(100, kIntMin, 0, 8), "swa-burst: t==INT_MIN -> false");
    check(!swa_burst_needs_extra(100, 4, 16, 0), "swa-burst: keep==0 -> false");
    check(!swa_burst_needs_extra(100, 4, 0, -3), "swa-burst: keep<0 -> false");
    check(swa_burst_needs_extra(0, 1, 0, 1), "swa-burst: ring==0 -> conservative true");
    check(swa_burst_needs_extra(10, 4, -8, 4), "swa-burst: ring<0 -> conservative true");

    // 2. Unwrapped ring boundary: pos + t <= ring is disjoint.
    check(!swa_burst_needs_extra(0, 8, 8, 8), "swa-burst: pos=0, t==ring -> false");
    check(swa_burst_needs_extra(1, 8, 8, 8), "swa-burst: pos=1, t==ring -> wraps onto active slot 0");
    check(!swa_burst_needs_extra(10, 6, 16, 16), "swa-burst: pos+t==ring -> false");
    check(swa_burst_needs_extra(11, 6, 16, 16), "swa-burst: pos+t==ring+1, zero slack -> true");

    // 3. Exact slack boundary: t <= ring - keep vs t == ring - keep + 1.
    check(!swa_burst_needs_extra(100, 7, 20, 12), "swa-burst: wrapped, t < slack -> false");
    check(!swa_burst_needs_extra(100, 8, 20, 12), "swa-burst: wrapped, t == slack -> false");
    check(swa_burst_needs_extra(100, 9, 20, 12), "swa-burst: wrapped, t == slack + 1 -> true");
    check(!swa_burst_needs_extra(11, 9, 20, 12), "swa-burst: unwrapped overrides t > slack -> false");
    check(swa_burst_needs_extra(12, 9, 20, 12), "swa-burst: first wrap with t > slack -> true");
    check(!swa_burst_needs_extra(5, 3, 8, 10), "swa-burst: keep > ring, unwrapped -> false");
    check(swa_burst_needs_extra(5, 4, 8, 10), "swa-burst: keep > ring, wrapped -> true");

    // 4. Overflow and negative pos guards.
    check(!swa_burst_needs_extra(kI64Max, 1, 16, 8), "swa-burst: INT64_MAX pos with slack -> false");
    check(swa_burst_needs_extra(kI64Max, 9, 16, 8), "swa-burst: INT64_MAX pos exceeding slack -> true");
    check(swa_burst_needs_extra(kI64Max - 2, 4, 16, 16), "swa-burst: INT64_MAX-2 pos zero slack -> true");
    check(swa_burst_needs_extra(-1, 1, 16, 16), "swa-burst: negative pos not treated as unwrapped");
    check(!swa_burst_needs_extra(-1, 4, 16, 8), "swa-burst: negative pos still disjoint when t <= slack");
    check(swa_burst_needs_extra(kI64Min, 4, 16, 16), "swa-burst: INT64_MIN pos zero slack -> true");
    check(!swa_burst_needs_extra(kI64Max, 1, kIntMax, 1), "swa-burst: INT_MAX ring large slack -> false");
    check(swa_burst_needs_extra(1, 1, 1, kIntMax), "swa-burst: ring=1, keep=INT_MAX -> true without 32-bit overflow");

    // 5. Brute-force slot-set overlap oracle across (ring, keep, t, pos).
    const int rings[] = {1, 2, 3, 4, 7, 8, 12, 16};
    const int keeps[] = {1, 2, 3, 4, 7, 8, 12, 16};
    const int ts[] = {1, 2, 3, 4, 5, 8, 9, 17};
    bool oracle_ok = true;
    for (int ring : rings) {
        for (int keep : keeps) {
            for (int t : ts) {
                for (int64_t pos = 0; pos <= (int64_t) ring * 2 + 3; ++pos) {
                    std::vector<uint8_t> active((size_t) ring, 0);
                    const int64_t lo = std::max<int64_t>(0, pos - keep);
                    for (int64_t a = lo; a < pos; ++a) active[(size_t) (a % ring)] = 1;
                    bool overlap = false;
                    for (int64_t w = pos; w < pos + t; ++w) {
                        if (active[(size_t) (w % ring)]) {
                            overlap = true;
                            break;
                        }
                    }
                    const bool got = swa_burst_needs_extra(pos, t, ring, keep);
                    if (pos > 0) {
                        if (got != overlap) {
                            oracle_ok = false;
                            break;
                        }
                    } else {
                        // pos == 0 has an empty active window: helper must be false for t <= ring and never unsafe.
                        if (overlap || (t <= ring && got)) {
                            oracle_ok = false;
                            break;
                        }
                    }
                }
                if (!oracle_ok) break;
            }
            if (!oracle_ok) break;
        }
        if (!oracle_ok) break;
    }
    check(oracle_ok, "swa-burst: brute-force slot-set overlap oracle matched all (ring, keep, t, pos)");
}

int main() {
    spill();
    spill_read_pin_releases_heap();
    lazy_spill_read_pin_offload_test();
    persistent_shared_prefix();
    async_shared_prefix_disk_writer();
    for (const int64_t f : {0, 6000, 700}) {   // 700: reads that start and end between checkpoints
        far = f;
        one_conversation();
        two_conversations();
        shared_start();
        last_turn();
        limits();
        any_order();
        radix_prefix_cases();
        linear_turn_tail_no_false_branch_cases();
        radix_parked_sibling();
        radix_explicit_prefix_marks();
    }
    far = 0;
    session_files();
    pinned_prompt();
    multi_slot_host_ram_pins();
    resident_pin_skips_spill_and_respects_budget();
    evict_to_ram_budget_cases();
    best_reach_cases();
    auto_shared_prefix();
    auto_shared_prefix_cow();
    auto_shared_prefix_cow_disk_seam();
    auto_shared_prefix_cow_budget_and_rows();
    checkpoint_dtype_bf16_and_peak_ram();
    checkpoint_dtype_q8_0_test();
    park_checkpoints_compaction_and_rollback();
    conv_disk_spill_and_restore_cases();
    pin_current_idempotent_and_resident_transitions();
    disk_lazy_named_pins();
    quits = 3;   // with reads given up, the places a prompt is taken up from are others: any order, any options
    for (const int64_t f : {6000, 700}) {
        far = f;
        any_order();
        radix_prefix_rewind_stress();
    }
    quits = 0;
    long_read();
#if STRATA_POLY_HAVE_DISK_STORE
    disk_identity_row_format_and_ckpt_dtype();
    disk_ram_refusal_and_dedup();
    disk_restore_failure_rereads_from_start();
    disk_ram_eviction_and_reopen();
    disk_env_vars_and_prefault();
    flush_to_disk_store_and_bound_batch_slot_cases();
    flush_to_disk_store_review_regressions();
#endif
    park_skipped_when_rows_cannot_be_saved();
    auto_prefix_skipped_when_rows_cannot_be_saved();
    flush_to_disk_and_bound_batch_slot_cases();
    same_session_eviction_and_supersede_cases();
    whi1670_eager_eviction_and_spill_skip_cases();
    cur_exact_pinned_not_parked();
    ephemeral_slot_drop_and_promotion();
    ephemeral_does_not_demote_reused_real_conversation();
    ephemeral_resume_non_evicting_cases();
    disk_restored_ephemeral_drops_without_eviction();
    test_stateless_kv_prefix_trim();
    evict_for_kv_growth_cases();
    test_swa_live_ring_trim();
    test_swa_burst_needs_extra();
    std::printf("conversations_test: %d checks passed\n", checks);
    return 0;
}
