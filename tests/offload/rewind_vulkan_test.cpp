// tests/offload/rewind_vulkan_test.cpp - VulkanModel::rewind_to, save_running and restore_running over a small pack written to disk in the real layout (model_pack.hpp), on a Vulkan
// device (lavapipe in the host build). Everything is BIT FOR BIT against a run that never read what was taken back: the running state's bytes, the logits and the picks.
//   rewind_vulkan_test nvfp4 | stq    the pack's experts; every expert on the card, and half of them on the host
//   rewind_vulkan_test cost           the copies at Qwen4-35B-A3B's sizes: what a window, a rewind, a save and a restore take on this device (printed; only the bytes are checked)
// The cells before a position are not compared directly: the logits of the tokens decoded after a rewind read all of them.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "basalt/platform/clock.hpp"
#include "model_pack.hpp"
#include "nvfp4_blobs.hpp"
#include "stq_blobs.hpp"
#include "vulkan_rewind.hpp"


using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace q4 = basalt::models::qwen4a3b;
using namespace tiny;

namespace {

constexpr int kChunk = 8, kAfter = 6;   // rows of a window, and the tokens decoded after a rewind
using Bytes = std::vector<uint8_t>;
uint64_t g_layer_budget = 0;   // VulkanOptions::layer_budget_bytes of every model opened: 0, or little enough that layers stream through the ring

std::vector<int32_t> some_tokens(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t((size_t) n);
    for (int32_t& x : t) x = (int32_t) (rng() % VOCAB);
    return t;
}

// a model and what a run of it leaves
struct Run {
    q4::VulkanModel model;
    std::string why;
    bool ok = true;
    bool must(bool did, const char* what) {
        CHECK_MSG(did, "%s: %s", what, why.c_str());
        return ok = ok && did;
    }
    bool open(VulkanDevice& dev, const std::string& path, int card_slots, int windows) {
        q4::VulkanOptions o;
        o.expert_card_slots = card_slots;
        o.layer_budget_bytes = g_layer_budget;
        o.max_cells = 96;
        o.prefill_chunk = kChunk;
        o.rewind_windows = windows;
        return must(model.open(dev, modelpack::kProfile, path, o, why), "open");
    }
    // tokens [from, from + n) of `t` in one call
    bool read(const std::vector<int32_t>& t, int from, int n, std::vector<float>* logits = nullptr, std::vector<int>* picks = nullptr) {
        if (n == 0) return true;
        if (n > 1) return must(model.step_batch(t.data() + from, n, q4::HeadRows::All, logits, picks, why), "step_batch");
        int pick = 0;
        if (!must(model.step(t[(size_t) from], logits, pick, why), "step")) return false;
        if (picks != nullptr) picks->assign(1, pick);
        return true;
    }
    Bytes state() {
        Bytes b(model.running_bytes());
        must(model.save_running(b.data(), b.size(), why), "save_running");
        return b;
    }
};

struct After {
    Bytes state;                       // where the decode starts
    std::vector<std::vector<float>> logits;
    std::vector<int> picks;
    Bytes last;                        // where it ends
};
// greedy decode of kAfter tokens from `first`
After decode(Run& r, int32_t first) {
    After a;
    a.state = r.state();
    int token = first;
    for (int i = 0; i < kAfter && r.ok; ++i) {
        std::vector<float> lg;
        int pick = 0;
        if (!r.must(r.model.step(token, &lg, pick, r.why), "step")) break;
        a.logits.push_back(lg);
        a.picks.push_back(pick);
        token = pick;
    }
    a.last = r.state();
    return a;
}

size_t bytes_apart(const Bytes& a, const Bytes& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}
size_t g_same = 0;
void same(const After& got, const After& want, const std::string& what) {
    size_t apart = 0, floats = 0;
    for (size_t i = 0; i < std::min(got.logits.size(), want.logits.size()); ++i)
        for (size_t j = 0; j < want.logits[i].size(); ++j) { ++floats; apart += std::memcmp(&got.logits[i][j], &want.logits[i][j], 4) != 0; }
    const size_t s0 = bytes_apart(got.state, want.state), s1 = bytes_apart(got.last, want.last);
    const bool ok = got.logits.size() == (size_t) kAfter && want.logits.size() == (size_t) kAfter && apart == 0 && got.picks == want.picks && s0 == 0 && s1 == 0;
    CHECK_MSG(ok, "%s: the state differs in %zu of %zu bytes, then %zu of %zu logits, the picks are %s, the state after them differs in %zu bytes", what.c_str(), s0, want.state.size(), apart, floats,
              got.picks == want.picks ? "the same" : "OTHERS", s1);
    g_same += ok;
}

// ---------------------------------------------------------------------------------------------------------------- the cases

// `at` tokens, then a window of 8 of which `keep` are kept, against a run that read `at + keep` tokens
void rejected_rows(VulkanDevice& dev, const std::string& path, int slots, const char* where) {
    Run a, b;   // one after the other on one device, each from an empty sequence every time
    if (!a.open(dev, path, slots, 1) || !b.open(dev, path, slots, 0)) return;
    const std::vector<int32_t> t = some_tokens(64, 5);
    for (const int at : {0, 1, 4, 6, 7, 13})   // every place in a block of 4 cells, and the first token of all in the window
        for (const int keep : {0, 1, 3, 4, 7}) {
            if (!a.must(a.model.reset(a.why), "reset") || !b.must(b.model.reset(b.why), "reset")) return;
            for (int i = 0; i < at; i += kChunk) { a.read(t, i, std::min(kChunk, at - i)); b.read(t, i, std::min(kChunk, at - i)); }
            a.model.arm_rewind(true);
            a.read(t, at, kChunk);
            a.model.arm_rewind(false);
            a.must(a.model.rewind_to(at + keep, a.why), "rewind_to");
            CHECK(a.model.position() == at + keep);
            b.read(t, at, keep);
            if (!a.ok || !b.ok) return;
            same(decode(a, 77), decode(b, 77), std::string(where) + ", 8 rows after " + std::to_string(at) + " tokens, the first " + std::to_string(keep) + " kept");
        }
    // a window of one row (step), taken back
    if (!a.must(a.model.reset(a.why), "reset") || !b.must(b.model.reset(b.why), "reset")) return;
    a.read(t, 0, 5); b.read(t, 0, 5);
    a.model.arm_rewind(true);
    a.read(t, 5, 1);
    a.model.arm_rewind(false);
    a.must(a.model.rewind_to(5, a.why), "rewind_to");
    same(decode(a, 77), decode(b, 77), std::string(where) + ", one step taken back");
}

// two windows, then back into the first; the same with room for one window is refused, and the refusal changes nothing
void across_windows(VulkanDevice& dev, const std::string& path, int slots, const char* where) {
    Run a, b, c, d;
    if (!a.open(dev, path, slots, 2) || !b.open(dev, path, slots, 0) || !c.open(dev, path, slots, 1) || !d.open(dev, path, slots, 0)) return;
    const std::vector<int32_t> t = some_tokens(64, 6);
    for (Run* r : {&a, &c}) {
        r->read(t, 0, 3);
        r->model.arm_rewind(true);
        r->read(t, 3, 8);
        r->read(t, 11, 8);
    }
    a.must(a.model.rewind_to(13, a.why), "rewind_to");       // inside the second
    a.must(a.model.rewind_to(8, a.why), "rewind_to");        // then across the edge, inside the first
    a.model.arm_rewind(false);
    b.read(t, 0, 3); b.read(t, 3, 5);
    same(decode(a, 9), decode(b, 9), std::string(where) + ", back across a window's edge");
    // rows read after a rewind can be taken back in their turn
    a.model.arm_rewind(true);
    const int now = a.model.position();
    a.read(t, 20, 8);
    a.must(a.model.rewind_to(now + 2, a.why), "rewind_to");
    a.model.arm_rewind(false);
    b.read(t, 20, 2);
    same(decode(a, 9), decode(b, 9), std::string(where) + ", a window after a rewind, taken back in its turn");

    // refusals: each in words, and nothing changed - d reads the same tokens and is never asked
    c.model.arm_rewind(false);
    d.read(t, 0, 3); d.read(t, 3, 8); d.read(t, 11, 8);
    const Bytes before = c.state();
    const auto refused = [&](bool did, std::initializer_list<const char*> words) {
        CHECK_MSG(!did, "accepted, and must be refused (\"%s\")", *words.begin());
        for (const char* w : words) CHECK_MSG(has(c.why, w), "the refusal does not say \"%s\": %s", w, c.why.c_str());
        CHECK_MSG(c.model.position() == 19 && bytes_apart(c.state(), before) == 0, "a refusal changed the model: %s", c.why.c_str());
    };
    refused(c.model.rewind_to(8, c.why), {"position 8", "gone", "position 11 is the earliest", "rewind_windows 1"});
    refused(c.model.rewind_to(20, c.why), {"position 20", "ends at 19"});
    refused(c.model.rewind_to(-1, c.why), {"position -1"});
    Bytes ck = c.state();
    refused(c.model.save_running(ck.data(), ck.size() - 1, c.why), {"a checkpoint is"});
    refused(c.model.restore_running(19, ck.data(), ck.size() - 1, c.why), {"a checkpoint is"});
    refused(c.model.restore_running(18, ck.data(), ck.size(), c.why), {"saved at 19"});
    Bytes junk = ck;
    junk[0] ^= 1;
    refused(c.model.restore_running(19, junk.data(), junk.size(), c.why), {"not a checkpoint"});
    CHECK(c.model.position() == d.model.position());
    same(decode(c, 9), decode(d, 9), std::string(where) + ", after seven refusals");
}

void to_zero(VulkanDevice& dev, const std::string& path, int slots, const char* where) {
    Run a, b;
    if (!a.open(dev, path, slots, 1) || !b.open(dev, path, slots, 0)) return;
    const std::vector<int32_t> t = some_tokens(64, 7);
    a.read(t, 0, 8); a.read(t, 8, 8); a.read(t, 16, 3);
    a.must(a.model.rewind_to(0, a.why), "rewind_to");   // no window holds it: the empty state needs none
    a.read(t, 30, 8);
    b.read(t, 30, 8);
    same(decode(a, 3), decode(b, 3), std::string(where) + ", back to position 0, then another sequence");
}

// a prompt read in chunks with a checkpoint between two of them; a second turn that shares the first 16 tokens and then differs
void checkpoints(VulkanDevice& dev, const std::string& path, int slots, const char* where) {
    Run a, b;
    if (!a.open(dev, path, slots, 0) || !b.open(dev, path, slots, 0)) return;
    std::vector<int32_t> turn1 = some_tokens(29, 8), turn2 = some_tokens(27, 9);
    std::copy(turn1.begin(), turn1.begin() + 16, turn2.begin());
    int pick = 0;
    const auto two_chunks = [&](auto& r, const auto& turn, int rest) {   // a prompt read as a chunk of 16 and one of `rest` more
        r.must(r.model.prefill(turn.data(), 16, nullptr, pick, r.why), "prefill");
        r.must(r.model.prefill(turn.data() + 16, rest, nullptr, pick, r.why), "prefill");
    };
    a.must(a.model.prefill(turn1.data(), 16, nullptr, pick, a.why), "prefill");
    const Bytes at16 = a.state();
    a.must(a.model.prefill(turn1.data() + 16, 13, nullptr, pick, a.why), "prefill");
    // the save between the chunks did not disturb the read
    two_chunks(b, turn1, 13);
    same(decode(a, pick), decode(b, pick), std::string(where) + ", a checkpoint saved between two chunks of a prompt");
    const Bytes at35 = a.state();   // 29 + 6
    // the second turn
    a.must(a.model.restore_running(16, at16.data(), at16.size(), a.why), "restore_running");
    CHECK(a.model.position() == 16);
    a.must(a.model.prefill(turn2.data() + 16, 11, nullptr, pick, a.why), "prefill");
    b.must(b.model.reset(b.why), "reset");
    two_chunks(b, turn2, 11);
    same(decode(a, pick), decode(b, pick), std::string(where) + ", a second turn from the shared prefix's checkpoint");
    // the first turn's end is not here any more: its cells were written over (33 tokens read since, but other ones)
    const Bytes now = a.state();
    a.read(some_tokens(8, 10), 0, 8);
    CHECK(a.model.position() >= 35);
    const Bytes later = a.state();
    CHECK(!a.model.restore_running(35, at35.data(), at35.size(), a.why) && has(a.why, "other tokens"));
    CHECK(bytes_apart(a.state(), later) == 0 && a.model.position() == 41);
    // back below it, the position is past the sequence's end
    a.must(a.model.restore_running(33, now.data(), now.size(), a.why), "restore_running");
    CHECK(!a.model.restore_running(35, at35.data(), at35.size(), a.why) && has(a.why, "has read 33"));
    a.must(a.model.restore_running(16, at16.data(), at16.size(), a.why), "restore_running");
}

// A log of one window makes no copy of the delta-net state: the window leaves the new state in the other of two places and they trade. What could take the wrong place for the state, each
// against a run that never had a log, and each with the state in either place when it happens.
struct Traded {
    Run a, b;   // a's windows may be taken back, b reads the same tokens plainly
    std::vector<int32_t> t = some_tokens(96, 31);
    std::string where;
    int at = 0;   // the tokens of the text both have read

    bool start(int plain) {
        at = 0;
        if (!a.must(a.model.reset(a.why), "reset") || !b.must(b.model.reset(b.why), "reset")) return false;
        return read(plain);
    }
    bool read(int n) {   // not armed: in place, wherever the state is
        a.read(t, at, n);
        b.read(t, at, n);
        at += n;
        return a.ok && b.ok;
    }
    bool window(int n, int keep) {
        a.model.arm_rewind(true);
        a.read(t, at, n);
        a.model.arm_rewind(false);
        if (keep < n) a.must(a.model.rewind_to(at + keep, a.why), "rewind_to");
        b.read(t, at, keep);
        at += keep;
        return a.ok && b.ok;
    }
    void compare(const std::string& what) { same(decode(a, 5), decode(b, 5), where + ", " + what); }
};

// A checkpoint of the state in either place (`saved` windows before it), brought back into either (`since` windows later).
void traded_checkpoint(Traded& r, int saved, int since) {
    const std::string what = "a checkpoint after " + std::to_string(saved) + " windows, brought back " + std::to_string(since) + " windows later";
    if (!r.start(5)) return;
    for (int i = 0; i < saved; ++i) r.window(8, 8);
    const Bytes ck = r.a.state(), plain = r.b.state();
    CHECK_MSG(bytes_apart(ck, plain) == 0, "%s, %s: the state saved", r.where.c_str(), what.c_str());
    const int pos = r.at;
    r.a.read(r.t, 60, 3);   // on from there, with other tokens, then windows: all of it gone after the restore
    r.a.model.arm_rewind(true);
    for (int i = 0; i < since; ++i) r.a.read(r.t, 64 + 8 * i, 8);
    r.a.model.arm_rewind(false);
    r.a.must(r.a.model.restore_running(pos, ck.data(), ck.size(), r.a.why), "restore_running");
    r.compare(what);
}

// A run of windows of 8 and plain reads: k >= 0 keeps k rows of a window, a read of n tokens is written -n.
void traded_run(Traded& r, const std::vector<int>& moves, const char* what) {
    bool ok = r.start(5);
    for (const int m : moves) ok = ok && (m >= 0 ? r.window(8, m) : r.read(-m));
    if (ok) r.compare(what);
}

void traded_places(VulkanDevice& dev, const std::string& path, int slots, const char* where) {
    Traded r;
    r.where = where;
    if (!r.a.open(dev, path, slots, 1) || !r.b.open(dev, path, slots, 0)) return;
    for (const int before : {1, 2, 3}) {   // a new sequence after an odd and an even number of windows
        r.start(5);
        for (int i = 0; i < before; ++i) r.window(8, 8);
        r.start(3);
        r.compare("a reset after " + std::to_string(before) + " windows");
    }
    for (const int saved : {0, 1})
        for (const int since : {0, 1, 2}) traded_checkpoint(r, saved, since);
    traded_run(r, {8, -1}, "a window kept whole, then one token");
    traded_run(r, {3, 6}, "two windows, a draft wrong in each");
    traded_run(r, {3, 6, 0, 1}, "four windows, a draft wrong in each");
    traded_run(r, {3, -1, 8, -8, 2}, "windows and tokens in turn");
    // the same window taken back twice: what was before it must still be there after rows of it were kept
    r.start(5);
    r.a.model.arm_rewind(true);
    r.a.read(r.t, 5, 8);
    r.a.model.arm_rewind(false);
    r.a.must(r.a.model.rewind_to(11, r.a.why), "rewind_to");
    r.a.must(r.a.model.rewind_to(7, r.a.why), "rewind_to");
    r.b.read(r.t, 5, 2);   // the two rows a kept
    r.compare("a window taken back to 6 rows and then to 2");
}

// what a window of a log of one costs: no copy of the state, neither before it nor when it is taken back
void trades_cost(VulkanDevice& dev, const std::string& path, const char* where) {
    Run a, b;
    if (!a.open(dev, path, E, 1) || !b.open(dev, path, E, 0)) return;
    const std::vector<int32_t> t = some_tokens(64, 13);
    const uint64_t sparse = LAYERS / 4, gdn = LAYERS - sparse;
    const auto commands = [&](const std::function<void()>& f) {
        const uint64_t d = dev.dispatch_commands(), c = dev.copy_commands();
        f();
        return std::pair<uint64_t, uint64_t>{dev.dispatch_commands() - d, dev.copy_commands() - c};
    };
    a.read(t, 0, 8); b.read(t, 0, 8);
    const auto plain = commands([&] { b.read(t, 8, 8); });
    a.model.arm_rewind(true);
    const auto armed = commands([&] { a.read(t, 8, 8); });
    a.model.arm_rewind(false);
    CHECK_MSG(armed.first == plain.first && armed.second == plain.second + sparse + 8, "%s: %llu copies more than plain, for %d attention layers and 8 rows of the n-gram history", where,
              (unsigned long long) (armed.second - plain.second), (int) sparse);
    const auto five = commands([&] { a.must(a.model.rewind_to(13, a.why), "rewind_to"); });
    const auto none = commands([&] { a.must(a.model.rewind_to(8, a.why), "rewind_to"); });
    CHECK(five.first == 2 * gdn + sparse && five.second == sparse + 1);
    CHECK(none.first == 0 && none.second == sparse + 1);
    const auto after = commands([&] { a.read(t, 8, 8); }), after_plain = commands([&] { b.read(t, 8, 8); });
    CHECK(after.first == after_plain.first && after.second == after_plain.second);   // not armed: what it always was
}

// two sequences on one device, their calls interleaved: each has its own undo log and history
void two_sessions(VulkanDevice& dev, const std::string& path, int slots, const char* where) {
    Run a, b, a0, b0;
    if (!a.open(dev, path, slots, 1) || !b.open(dev, path, slots, 1) || !a0.open(dev, path, slots, 0) || !b0.open(dev, path, slots, 0)) return;
    std::vector<int32_t> ta = some_tokens(40, 11), tb = some_tokens(40, 12);
    std::copy(ta.begin(), ta.begin() + 8, tb.begin());   // the same first 8 tokens
    a.read(ta, 0, 8); b.read(tb, 0, 8);
    const Bytes a8 = a.state();
    a.model.arm_rewind(true); b.model.arm_rewind(true);
    a.read(ta, 8, 8); b.read(tb, 8, 8);
    a.model.arm_rewind(false); b.model.arm_rewind(false);
    a.must(a.model.rewind_to(11, a.why), "rewind_to");   // b's window, opened after a's, is still b's
    b.must(b.model.rewind_to(13, b.why), "rewind_to");
    const Bytes a11 = a.state();
    a0.read(ta, 0, 8); a0.read(ta, 8, 3);
    b0.read(tb, 0, 8); b0.read(tb, 8, 5);
    const After ga = decode(a, 4), gb = decode(b, 4);
    same(ga, decode(a0, 4), std::string(where) + ", the first of two sessions");
    same(gb, decode(b0, 4), std::string(where) + ", the second of two sessions");
    // a's checkpoint past the shared prefix is refused by b, whatever a has read; within it b's own cells are the ones it needs
    const Bytes before = b.state();
    CHECK(!b.model.restore_running(11, a11.data(), a11.size(), b.why) && has(b.why, "other tokens"));
    CHECK(bytes_apart(b.state(), before) == 0);
    b.must(b.model.restore_running(8, a8.data(), a8.size(), b.why), "restore_running");
    b0.must(b0.model.reset(b0.why), "reset");
    b0.read(tb, 0, 8);
    b.read(tb, 20, 5); b0.read(tb, 20, 5);
    same(decode(b, 4), decode(b0, 4), std::string(where) + ", a session from the other's checkpoint of the prefix they share");
}

// what the log costs in commands: nothing while it is off or not armed
struct Commands { uint64_t dispatches = 0, copies = 0; };
Commands commands_of(VulkanDevice& dev, Run& r, const std::vector<int32_t>& t, int from, int n, bool armed) {
    r.model.arm_rewind(armed);
    const uint64_t d = dev.dispatch_commands(), c = dev.copy_commands();
    r.read(t, from, n);
    const Commands out{dev.dispatch_commands() - d, dev.copy_commands() - c};
    r.model.arm_rewind(false);
    return out;
}
void costs_nothing(VulkanDevice& dev, const std::string& path, int slots, const char* where) {
    Run bare, off, on;   // the same tokens to each: never armed; armed with no window to keep; armed with two
    if (!bare.open(dev, path, slots, 0) || !off.open(dev, path, slots, 0) || !on.open(dev, path, slots, 2)) return;
    const std::vector<int32_t> t = some_tokens(64, 13);
    const int sparse = LAYERS / 4, gdn = LAYERS - sparse;
    int at = 0;
    for (const int n : {1, 8}) {
        const Commands base = commands_of(dev, bare, t, at, n, false), idle = commands_of(dev, on, t, at, n, false);
        commands_of(dev, off, t, at, n, false);
        const Commands base2 = commands_of(dev, bare, t, at + n, n, false);
        const Commands asked = commands_of(dev, off, t, at + n, n, true), armed = commands_of(dev, on, t, at + n, n, true);
        std::printf("%s, a call of %d rows: %llu dispatches and %llu copies without the log, %llu and %llu with it not armed; the next call %llu and %llu without, %llu and %llu armed\n", where, n, (unsigned long long) base.dispatches,
                    (unsigned long long) base.copies, (unsigned long long) idle.dispatches, (unsigned long long) idle.copies, (unsigned long long) base2.dispatches, (unsigned long long) base2.copies, (unsigned long long) armed.dispatches, (unsigned long long) armed.copies);
        CHECK(idle.dispatches == base.dispatches && idle.copies == base.copies);
        CHECK(asked.dispatches == base2.dispatches && asked.copies == base2.copies);   // armed with rewind_windows 0: nothing either
        CHECK(armed.dispatches == base2.dispatches && armed.copies == base2.copies + (uint64_t) (2 * gdn + sparse + n));
        at += 2 * n;
    }
    // and the rewind itself: K rows kept are two dispatches a delta-net layer and one an attention layer; none kept is copies alone
    for (const int keep : {3, 0}) {
        commands_of(dev, on, t, 0, 8, true);
        const uint64_t d = dev.dispatch_commands(), c = dev.copy_commands();
        on.must(on.model.rewind_to(on.model.position() - 8 + keep, on.why), "rewind_to");
        const uint64_t dd = dev.dispatch_commands() - d, dc = dev.copy_commands() - c;
        std::printf("%s, keeping %d of 8 rows: %llu dispatches, %llu copies\n", where, keep, (unsigned long long) dd, (unsigned long long) dc);
        CHECK(dd == (uint64_t) (keep > 0 ? 2 * gdn + sparse : 0) && dc == (uint64_t) (2 * gdn + sparse + 1));
    }
    CHECK(on.model.memory().scratch > off.model.memory().scratch);
}

// ---------------------------------------------------------------------------------------------------------------- the cost at the real sizes

double ms_of(VulkanDevice& dev, const std::function<Outcome()>& f, int times) {   // the median, the device idle before and after
    std::vector<double> v;
    for (int i = 0; i < times; ++i) {
        (void) dev.sync();
        const auto t0 = std::chrono::steady_clock::now();
        Outcome o = f();
        if (o.ok) o = dev.sync();
        CHECK_MSG(o.ok, "%s", o.why.c_str());
        v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int cost(VulkanDevice& dev) {
    // Qwen4-35B-A3B: 30 delta-net layers of 32 value heads of 128, 10 attention layers with keys of 128, an n-gram history of 9 rows of 4 x 2048
    q4::RewindShape s;
    s.gdn_dim = 128; s.gdn_k_heads = 16; s.gdn_v_heads = 32; s.idx_dim = 128; s.idx_block = 4; s.n_rot = 64; s.ngram_floats = 9 * 4 * 2048; s.rows = 16;
    constexpr int kGdn = 30, kSparse = 10, kTimes = 9;
    dev.set_sync_timeout_ns(kTestSyncTimeoutNs);
    CHECK(dev.set_batching(true).ok);
    std::vector<Span> owned;
    const auto fresh = [&](uint64_t floats, uint32_t seed) {
        owned.push_back(upload_floats(dev, random_floats((size_t) floats, -1.0f, 1.0f, seed)));
        return owned.back();
    };
    std::vector<q4::RewindLayer> layers;
    for (int l = 0; l < kGdn + kSparse; ++l) {
        q4::RewindLayer a;
        a.sparse = l % 4 == 3;
        if (a.sparse) { a.tail = fresh(s.tail_floats(), (uint32_t) l); a.dead = fresh((uint64_t) s.idx_dim, (uint32_t) l + 300); }
        else { a.state = fresh(s.state_floats(), (uint32_t) l); a.hist = fresh(3 * s.channels(), (uint32_t) l + 100); }
        layers.push_back(a);
    }
    const Span ngram = fresh(s.ngram_floats, 200), rope = fresh(64 * 64, 201);
    std::vector<int32_t> tokens = some_tokens(16384 + 64, 14);
    {
        q4::RewindLog log;
        Outcome o = log.open(dev, s, layers, ngram, rope, 1, 1);
        CHECK_MSG(o.ok, "open: %s", o.why.c_str());
        if (!o.ok) return 1;
        log.arm(true);
        std::vector<Span> rows(5);
        const q4::RewindLog::Rows to{&rows[0], &rows[1], &rows[2], &rows[3], &rows[4]};
        Queue& q = dev.queue();
        const auto window = [&](int n) {
            Outcome w = log.begin(16384, n);
            for (int l = 0; l < (int) layers.size() && w.ok; ++l) w = log.layer(q, l, &to);
            for (int r = 0; r < n && w.ok; ++r) w = log.ngram(q, r);
            log.end();
            return w;
        };
        const double mb = 1e-6;
        std::printf("COST device %s: running state %.1f MB; a window of up to %d rows keeps %.1f MB on the device (%.1f MB for 8 rows), a checkpoint is %.1f MB of host memory\n", dev.desc().name.c_str(),
                    q4::rewind_state_bytes(s, kGdn, kSparse) * mb, s.rows, q4::rewind_window_bytes(s, kGdn, kSparse, 1) * mb,
                    [&] { q4::RewindShape e = s; e.rows = 8; return q4::rewind_window_bytes(e, kGdn, kSparse, 1) * mb; }(), log.checkpoint_bytes() * mb);
        for (const int n : {1, 8, 16}) std::printf("COST arming a window of %d rows: %.3f ms\n", n, ms_of(dev, [&] { return window(n); }, kTimes));
        for (const int keep : {0, 1, 3, 5, 7}) {
            std::vector<double> v;
            for (int i = 0; i < kTimes; ++i) {
                CHECK(window(8).ok);
                v.push_back(ms_of(dev, [&] { return log.to(q, 16384 + keep, 16384 + 8); }, 1));
            }
            std::sort(v.begin(), v.end());
            std::printf("COST taking back a window of 8 with %d rows kept: %.3f ms\n", keep, v[v.size() / 2]);
        }
        log.arm(false);
        Bytes ck(log.checkpoint_bytes());
        CHECK(log.save(q, 16384, tokens, ck.data(), ck.size()).ok);   // the first one also makes its staging memory
        std::printf("COST save_running at 16384 tokens: %.3f ms\n", ms_of(dev, [&] { return log.save(q, 16384, tokens, ck.data(), ck.size()); }, kTimes));
        std::printf("COST restore_running at 16384 tokens: %.3f ms\n", ms_of(dev, [&] { return log.restore(q, 16384, 16384, tokens, ck.data(), ck.size()); }, kTimes));
        Bytes again(ck.size());
        CHECK(log.save(q, 16384, tokens, again.data(), again.size()).ok && again == ck);
        // a call that fails in the middle: armed, it is taken back; not armed, the state is of no position, and that is said
        log.arm(true);
        CHECK(log.begin(16384, 8).ok);
        for (int l = 0; l < 6; ++l) {
            CHECK(log.layer(q, l, &to).ok);
            const Span hit = layers[(size_t) l].sparse ? layers[(size_t) l].tail : log.place(l).state_out;   // where the call leaves its state
            CHECK(dev.fill_async(q, hit.buf, hit.offset * 4, 256, 0x3f800000).ok);
        }
        CHECK(!log.save(q, 16384, tokens, again.data(), again.size()).ok);
        CHECK(log.to(q, 16384, 16384).ok);
        CHECK(log.save(q, 16384, tokens, again.data(), again.size()).ok && again == ck);
        log.arm(false);
        CHECK(log.begin(16384, 8).ok);
        o = log.to(q, 16384, 16384);
        CHECK(!o.ok && has(o.why, "failed in the middle"));
        CHECK(log.restore(q, 16384, 16384, tokens, ck.data(), ck.size()).ok && log.to(q, 16384, 16384).ok);
    }
    for (Span& b : owned) dev.free(b.buf);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (mode == "cost") {
        cost(dev);
        return finish("rewind_vulkan_test cost");
    }
    const bool stq = mode == "stq";
    dev.set_lifetime_check(true);
    cpu::NativeFmt f;
    std::string err;
    if (!stq && !cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, f, err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", err.c_str());
        return 1;
    }
    Weights w = modelpack::weights_for(f, stq);
    synth::TempDir dir;
    const std::string path = modelpack::write_model(dir.path, w, f, modelpack::Faults{}, "model.basalt");
    for (const int slots : {E, E / 2}) {
        const std::string where = mode + (slots == E ? ", every expert on the card" : ", half the experts on the host");
        rejected_rows(dev, path, slots, where.c_str());
        across_windows(dev, path, slots, where.c_str());
        to_zero(dev, path, slots, where.c_str());
        checkpoints(dev, path, slots, where.c_str());
        two_sessions(dev, path, slots, where.c_str());
        costs_nothing(dev, path, slots, where.c_str());
        traded_places(dev, path, slots, where.c_str());
    }
    trades_cost(dev, path, mode.c_str());
    {   // layers streaming through the ring: a replay needs none of their weights
        Run r;
        if (r.open(dev, path, E, 0)) g_layer_budget = r.model.memory().layer_bundles * 85 / 100;
        Run s;
        if (s.open(dev, path, E, 0)) CHECK(s.model.memory().resident_layers < LAYERS);
    }
    const std::string where = mode + ", layers through the ring";
    rejected_rows(dev, path, E, where.c_str());
    checkpoints(dev, path, E, where.c_str());
    CHECK_MSG(dev.lifetime_breaches() == 0, "freed under queued work: %s", dev.last_lifetime_breach().c_str());
    std::printf("%zu comparisons bit-identical (state, logits, picks, state after)\n", g_same);
    return finish(("rewind_vulkan_test " + mode).c_str());
}
