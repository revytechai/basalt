// tests/offload/op_session_cache_test.cpp - what the server's caches ask of a backend's session (model/op_session.hpp), in the serve loop's own order of calls, on a Vulkan device
// (lavapipe in the host build) over the pack of model_vulkan_test. Every reply is BIT FOR BIT (logits and picks) that of a session that read the whole prompt and nothing else.
//   * the prompt cache: a checkpoint between two parts of a prompt (running_state), a later prompt that shares the start and differs after it (running_state, running_restored);
//   * the conversation cache: a conversation parked (running_state, save_cells), another one in its place, the first one back (restore_cells, running_restored, set_history);
//   * what does not belong is refused in words: cells of another KV format or size, a running state of other tokens;
//   * a model call that fails after it changed the state, in a prompt, in a window and in a scoring window: whatever request comes next is as if it had not been.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/op_session.hpp"
#include "basalt/platform/clock.hpp"
#include "watched_model.hpp"

#include <cstring>

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
namespace md = basalt::model;
namespace core = basalt::core;
using namespace tiny;

namespace {

constexpr int kRows = 4, kCells = 64, kReply = 6;

struct Reply { std::vector<int32_t> tokens; std::vector<std::vector<float>> logits; std::string why; bool ok = true; };

std::string g_path;
struct Server {   // a session as the serve loop uses it
    Env e;
    Watched model;
    std::unique_ptr<md::OpSession> s;
    explicit Server(int rewind_windows = 0, uint64_t binding_range = 0, bool int8 = false, int rows = kRows, int cells = kCells, uint64_t layer_budget = 0) {
        open_or_skip(e);
        q4::VulkanOptions o;
        o.expert_card_slots = E;
        o.max_cells = cells;
        o.prefill_chunk = rows;
        o.layer_budget_bytes = layer_budget;
        o.rewind_windows = rewind_windows;
        o.binding_range_bytes = binding_range;
        o.kv_int8 = int8;
        std::string why;
        CHECK_MSG(model.m.open(*e.dev, modelpack::kProfile, g_path, o, why), "open: %s", why.c_str());
        s = std::make_unique<md::OpSession>(model, "tiny");
        s->set_timed_drafts(false);   // no clock: every pass has `rows` rows, so a stop falls inside the pass it is meant for on every machine
    }
    md::Result part(const std::vector<int32_t>& ids, int from, int to) {
        md::PrefillRequest p;
        p.tokens = ids.data() + from;
        p.n_tokens = to - from;
        p.pos = from;
        return to > from ? s->prefill_chunk(p) : md::Result{};
    }
    // the request `ids` whose first `from` tokens the session holds: the prompt but its last token, then the reply
    Reply ask(const std::vector<int32_t>& ids, int from = 0, const basalt::kernels::SamplerParams* sp = nullptr) {
        Reply r;
        (void) s->set_logit_bias(nullptr);   // the server's first call of every request
        md::Result res = part(ids, from, (int) ids.size() - 1);
        int32_t token = ids.back();
        for (int i = 0; res.ok() && i < kReply; ++i) {
            std::vector<float> lg((size_t) VOCAB);
            int32_t next = -1;
            basalt::kernels::SamplerParams p = sp != nullptr ? *sp : basalt::kernels::SamplerParams{};
            p.counter = (uint64_t) i;
            if (sp == nullptr) p.greedy = true;
            md::DecodeRequest d;
            d.tokens = &token;
            d.n_tokens = 1;
            d.pos = (int64_t) ids.size() - 1 + i;
            d.next_token = &next;
            d.logits = lg.data();
            d.sampling = &p;
            res = s->decode_window(d);
            if (!res.ok()) break;
            r.tokens.push_back(next);
            r.logits.push_back(lg);
            token = next;
        }
        r.ok = res.ok();
        r.why = res.message;
        return r;
    }
    std::vector<uint8_t> checkpoint(int64_t pos) {   // Runtime::capture_check
        core::RunningState rs;
        const md::Result r = s->running_state(pos, true, rs);
        CHECK_MSG(r.ok(), "running_state(%lld): %s", (long long) pos, r.message.c_str());
        CHECK(rs.host_only);   // the server locks no page and asks no CUDA device for it (session_pool.cpp)
        CHECK_MSG(rs.regions.empty() && rs.peer_regions.empty() && rs.further.empty() && rs.bytes() == s->running_bytes(), "a checkpoint must be host bytes alone: a region is a CUDA pointer");
        return rs.head;
    }
    md::Result mount(int64_t pos, const std::vector<uint8_t>& bytes) {   // SessionRuntime::restore_running_from
        core::RunningState rs;
        if (const md::Result r = s->running_state(pos, false, rs); !r.ok()) return r;
        CHECK(rs.host_only && rs.bytes() == bytes.size());
        return s->running_restored(pos, bytes.data());
    }
};

size_t g_equal = 0;
void same(const Reply& got, const Reply& want, const char* what) {
    size_t apart = 0;
    for (size_t i = 0; i < std::min(got.logits.size(), want.logits.size()); ++i)
        for (size_t v = 0; v < want.logits[i].size(); ++v) apart += std::memcmp(&got.logits[i][v], &want.logits[i][v], 4) != 0;
    const bool ok = got.ok && want.ok && got.tokens.size() == (size_t) kReply && got.tokens == want.tokens && apart == 0;
    CHECK_MSG(ok, "%s: %s, %zu logits differ (%s)", what, got.tokens == want.tokens ? "the same text" : "ANOTHER TEXT", apart, got.why.c_str());
    g_equal += ok;
}

std::vector<int32_t> some(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t((size_t) n);
    for (int32_t& x : t) x = (int32_t) (rng() % VOCAB);
    return t;
}
std::vector<int32_t> operator+(std::vector<int32_t> a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
Reply fresh(const std::vector<int32_t>& ids, const basalt::kernels::SamplerParams* sp = nullptr, bool int8 = false) { Server f(0, 0, int8); return f.ask(ids, 0, sp); }

struct Parked { std::vector<uint8_t> state; std::vector<core::ConversationKv> kv; std::vector<int32_t> ids; };
Parked park(Server& v, const std::vector<int32_t>& ids) {   // SessionRuntime::capture
    Parked p;
    p.ids = ids;
    p.state = v.checkpoint((int64_t) ids.size());
    const md::Result r = v.s->save_cells(p.kv, (int64_t) ids.size());
    CHECK_MSG(r.ok(), "save_cells: %s", r.message.c_str());
    size_t bytes = 0;
    for (const core::ConversationKv& k : p.kv) bytes += k.k.size() + k.v.size() + k.k_scale.size() + k.v_scale.size() + k.pooled.size();
    CHECK_MSG(bytes == v.s->cells_bytes((int64_t) ids.size()), "the cells are %zu bytes, cells_bytes said %zu", bytes, v.s->cells_bytes((int64_t) ids.size()));
    return p;
}
md::Result back(Server& v, const Parked& p) {   // SessionRequest::restore_image
    const int64_t n = (int64_t) p.ids.size();
    md::Result r = v.s->restore_cells(p.kv, n);
    if (r.ok()) r = v.mount(n, p.state);
    if (r.ok()) r = v.s->set_history(p.ids.data(), n);
    return r;
}

void prompt_cache(const std::vector<int32_t>& one, const std::vector<int32_t>& two) {
    for (const int windows : {0, 1}) {   // without the undo log of drafts, and with it: a mount drops what the log holds
        Server v(windows);
        CHECK(v.part(one, 0, 13).ok());
        const std::vector<uint8_t> at13 = v.checkpoint(13);
        const Reply first = v.ask(one, 13);
        same(first, fresh(one), "a prompt with a checkpoint between its parts");
        CHECK(v.mount(13, at13).ok());
        const long before = v.model.read;
        const Reply second = v.ask(two, 13);
        CHECK_MSG(v.model.read - before == (long) two.size() - 13 + kReply - 1, "the second prompt read %ld tokens, %zu are new", v.model.read - before, two.size() - 13);
        same(second, fresh(two), "a prompt that goes on from the shared start");
        // the thinking temperature starts over with every request, also one that goes on exactly where the session stands and has no prompt left to read
        basalt::kernels::SamplerParams th;
        th.greedy = true;
        th.think_temperature = 3.0f;
        th.think_close_id = 999;   // never picked: the whole reply is thought
        th.top_k = 200;
        th.seed = 3;
        const std::vector<int32_t> more = two + std::vector<int32_t>(second.tokens.begin(), second.tokens.end() - 1) + some(3, 4);
        const Reply thought = v.ask(more, (int) two.size() + kReply - 1, &th);
        th.think_close_id = thought.tokens[1];   // now it ends in the second window, and the rest of the reply is greedy
        const Reply closed = v.ask(more, (int) more.size() - 1, &th);
        same(closed, fresh(more, &th), "the same prompt again, sampled while it thinks");
        const std::vector<int32_t> on = more + closed.tokens;
        CHECK(v.s->positions() == (int64_t) on.size() - 1);
        const Reply again = fresh(on, &th);
        CHECK_MSG(again.tokens != fresh(on).tokens, "the thinking temperature changes nothing here: the next check could not fail");
        same(v.ask(on, (int) on.size() - 1, &th), again, "a request that goes on where the last one ended, thinking anew");
        const std::vector<uint8_t> end = v.checkpoint(v.s->positions());
        {
            Server m(windows);
            CHECK(m.part(one, 0, 13).ok());
            const std::vector<uint8_t> c13 = m.checkpoint(13);
            (void) m.ask(one, 13);
            CHECK(m.mount(13, c13).ok());
            m.model.fail_in = 1;
            CHECK(!m.part(two, 13, 15).ok());
            CHECK_MSG(!m.part(two, 17, 18).ok(), "after a failure the session went on from tokens of the conversation before the checkpoint was mounted");
        }
        // a position that is gone, and one that never was
        core::RunningState rs;
        CHECK(!v.s->running_state(kCells + 1, true, rs).ok());
        CHECK(!v.mount(v.s->positions() + 1, end).ok());
    }
}

// the server started again with the other --kv: the parked conversation is refused, the session is as it was, and the conversation read in full is right
void other_format(const Parked& pa, const std::vector<int32_t>& a2, const std::vector<int32_t>& b, bool int8) {
    Server other(0, 0, !int8);
    const Reply before_it = other.ask(b);
    const int64_t held = other.s->positions();
    const std::vector<uint8_t> state = other.checkpoint(held);
    const md::Result no = back(other, pa);
    CHECK_MSG(!no.ok() && has(no.message, int8 ? "KV format 1, this start keeps format 0" : "KV format 0, this start keeps format 1"), "a conversation of the other KV format: %s", no.ok() ? "taken" : no.message.c_str());
    CHECK_MSG(other.s->positions() == held && other.checkpoint(held) == state, "the refused conversation changed the session");
    same(before_it, fresh(b, nullptr, !int8), "the other server before it");
    same(other.ask(a2), fresh(a2, nullptr, !int8), "the refused conversation read in full");
    CHECK_MSG(fresh(a2, nullptr, !int8).logits != fresh(a2, nullptr, int8).logits, "the two KV formats give the same logits: the check above could not fail");
}

// what does not fit is refused, before anything of the session goes where that can be known, and a restore that stops halfway leaves nothing behind
void refusals(Server& v, const Parked& pa, const std::vector<int32_t>& b) {
    const int64_t n_a = (int64_t) pa.ids.size();
    // cells of another KV format (a server started with other flags since), of fewer positions, or with a buffer cut short
    const std::vector<uint8_t> now = v.checkpoint(v.s->positions());
    const int64_t at = v.s->positions();
    const auto refused = [&](const std::vector<core::ConversationKv>& kv, int64_t n, const char* word) {
        const md::Result x = v.s->restore_cells(kv, n);
        CHECK_MSG(!x.ok() && has(x.message, word), "cells that do not fit (\"%s\"): %s", word, x.ok() ? "taken" : x.message.c_str());
        CHECK_MSG(v.s->positions() == at && v.checkpoint(at) == now, "a refused conversation changed the session");
    };
    std::vector<core::ConversationKv> other = pa.kv;
    other[0].format = 6;
    refused(other, n_a, "KV format 6");
    other = pa.kv;
    other[0].v.pop_back();
    refused(other, n_a, "another layout");
    refused(pa.kv, n_a + 4, "another layout");
    refused({}, n_a, "layers");
    // a running state that was not saved after these tokens: refused at the end of the restore, and the session is an empty one that serves
    Parked wrong = pa;
    wrong.ids[3] ^= 1;
    const md::Result x = back(v, wrong);
    CHECK_MSG(!x.ok() && has(x.message, "other tokens"), "a running state of other tokens: %s", x.message.c_str());
    same(v.ask(b), fresh(b), "a request after a refused restore");
    // a restore that stops after the cells: the next request ends it, and a checkpoint mounted later is one of this conversation, taken at once
    CHECK(v.s->restore_cells(pa.kv, n_a).ok());
    const Reply r = v.ask(b);
    same(r, fresh(b), "a request after a restore that stopped halfway");
    const int64_t end = v.s->positions();
    const std::vector<uint8_t> state = v.checkpoint(end);
    const std::vector<int32_t> on = b + std::vector<int32_t>(r.tokens.begin(), r.tokens.end() - 1) + some(3, 9);
    CHECK((int64_t) on.size() == end + 3);
    (void) v.ask(on, (int) end);
    CHECK(v.mount(end, state).ok());
    CHECK_MSG(v.s->positions() == end, "the checkpoint mounted after a restore that stopped halfway: the session is at %lld, not at %lld", (long long) v.s->positions(), (long long) end);
    same(v.ask(on, (int) end), fresh(on), "a turn from a checkpoint after a restore that stopped halfway");
}

void conversation_cache() {
    for (const bool int8 : {false, true}) for (const uint64_t range : {uint64_t(0), uint64_t(4096)}) {   // both forms of the K/V, the pools whole and in banks
        Server v(0, range, int8);
        CHECK((v.model.m.memory().kv_banks > 1) == (range != 0));
        const std::vector<int32_t> a = some(18, 6), b = some(21, 7);   // nothing in common, not even the first token, whose key the index keeps apart
        CHECK(a[0] != b[0]);
        const Reply ra = v.ask(a);
        const std::vector<int32_t> a_all = a + std::vector<int32_t>(ra.tokens.begin(), ra.tokens.end() - 1);
        const Parked pa = park(v, a_all);
        same(v.ask(b), fresh(b, nullptr, int8), "another conversation in the parked one's place");
        const std::vector<int32_t> a2 = a_all + some(5, 8);
        const md::Result r = back(v, pa);
        CHECK_MSG(r.ok(), "the parked conversation back: %s", r.message.c_str());
        const long before = v.model.read;
        same(v.ask(a2, (int) a_all.size()), fresh(a2, nullptr, int8), "the parked conversation goes on");
        CHECK_MSG(v.model.read - before == 5 + kReply - 1, "it read %ld tokens, 5 are new", v.model.read - before);
        if (range != 0) continue;
        other_format(pa, a2, b, int8);
        if (!int8) refusals(v, pa, b);
    }
}

// a failed call: in the prompt's second pass, in the reply's third window, and in a scoring window (which can be taken back when windows are kept)
void failed_calls(const std::vector<int32_t>& one, const std::vector<int32_t>& two) {
    for (const int windows : {0, 1})
        for (const int where : {0, 1, 2}) {
            for (const int next : {0, 1, 2}) {   // the request after it: the same one again where it stopped, from the shared start, or another from position 0
                Server v(windows);
                CHECK(v.part(one, 0, 13).ok());
                const std::vector<uint8_t> at13 = v.checkpoint(13);
                md::Result failed;
                int held = 13;   // the tokens of `ids` the session still holds
                std::vector<int32_t> ids = one;
                if (where == 0) {
                    v.model.fail_in = 2;
                    failed = v.part(one, 13, (int) one.size());
                    held = 13 + kRows;
                } else if (where == 1) {
                    v.model.fail_in = 2 + 3;   // two passes of the prompt, then the third window
                    const Reply r = v.ask(one, 13);
                    failed = {r.ok ? md::Status::Ok : md::Status::Error, r.why};
                    ids = one + r.tokens;
                    held = (int) one.size() + 1;
                } else {
                    v.model.fail_in = 1;
                    std::vector<int32_t> picks((size_t) kRows);
                    md::DecodeRequest d;
                    d.tokens = one.data() + 13;
                    d.n_tokens = kRows;
                    d.pos = 13;
                    d.row_tokens = picks.data();
                    failed = v.s->decode_window(d);
                }
                CHECK_MSG(!failed.ok() && has(failed.message, "injected"), "the injected failure: %s", failed.message.c_str());
                core::RunningState rs;
                std::vector<core::ConversationKv> kv;
                CHECK_MSG(!v.s->running_state(v.s->positions(), true, rs).ok() && !v.s->save_cells(kv, 13).ok(), "a session that failed gave its state to a cache");
                char what[160];
                std::snprintf(what, sizeof what, "after a failure in %s (%d windows kept), %s", where == 0 ? "a prompt" : where == 1 ? "a reply" : "a scoring window", windows,
                              next == 0 ? "the same request where it stopped" : next == 1 ? "another one from the checkpoint" : "another one from its start");
                if (next == 0) same(v.ask(ids, held), fresh(ids), what);
                else if (next == 1) { CHECK(v.mount(13, at13).ok()); same(v.ask(two, 13), fresh(two), what); }
                else same(v.ask(two), fresh(two), what);
            }
        }
}

// ---- a client that goes away inside a long pass, at every layer's border: the read ends there with nothing more given to the device, the half-advanced state is handed to nobody, and the same
// prompt then gives a fresh session's reply, bit for bit, from the last checkpoint and from position 0
constexpr int kLongRows = 128, kLongCells = 512, kChunkAt = 128;   // a pass above q4::kUnstoppedRows; the checkpoint after the first one
struct Stop {
    md::Result result;
    int asked = 0;
    uint64_t dispatches_after = 0;   // given to the device once the stop had said so
    double seconds = 0;              // from the stop's answer to the return
};
Stop stop_at(Server& v, const std::vector<int32_t>& ids, int from, int ask) {
    using Clock = std::chrono::steady_clock;
    Stop r;
    uint64_t seen = 0;
    Clock::time_point said{};
    md::PrefillRequest p;
    p.tokens = ids.data() + from;
    p.n_tokens = (int) ids.size() - 1 - from;
    p.pos = from;
    p.stop = [&] {
        if (++r.asked != ask) return false;
        seen = v.e.dev->dispatch_commands();
        said = Clock::now();
        return true;
    };
    r.result = v.s->prefill_chunk(p);
    r.dispatches_after = v.e.dev->dispatch_commands() - seen;
    r.seconds = std::chrono::duration<double>(Clock::now() - said).count();
    return r;
}

void stopped_inside_a_pass() {
    static_assert(kLongRows > q4::kUnstoppedRows);
    const std::vector<int32_t> ids = some(400, 21);
    Server f(0, 0, false, kLongRows, kLongCells);
    const Reply want = f.ask(ids);
    double slowest = 0;
    const int failures_before = g_fail;
    // every layer resident, and with a byte less than all of them take: some then stream through the ring, which must begin the next pass at its first layer again
    struct Case { uint64_t budget; int layer; };
    std::vector<Case> cases;
    for (const uint64_t budget : {(uint64_t) 0, f.model.m.memory().layer_bundles - 1})
        for (int layer = 0; layer < LAYERS; ++layer) cases.push_back({budget, layer});
    for (const auto& [budget, layer] : cases)
        for (const bool checkpoint : {true, false}) {
            Server v(0, 0, false, kLongRows, kLongCells, budget);
            CHECK((v.model.m.memory().resident_layers == LAYERS) == (budget == 0));
            CHECK(v.part(ids, 0, kChunkAt).ok());
            const std::vector<uint8_t> state = v.checkpoint(kChunkAt);
            const Stop s = stop_at(v, ids, kChunkAt, 2 + layer);   // the session asks once before the pass, then the model before each layer
            char what[160];
            std::snprintf(what, sizeof what, "stopped before layer %d (%s), then the same prompt from %s", layer, budget == 0 ? "all resident" : "a ring", checkpoint ? "the checkpoint" : "position 0");
            CHECK_MSG(s.result.ok(), "%s: a stop is no failure: %s", what, s.result.message.c_str());
            CHECK_MSG(s.asked == 2 + layer && s.dispatches_after == 0, "%s: asked %d times, then %llu dispatches more", what, s.asked, (unsigned long long) s.dispatches_after);
            core::RunningState rs;
            std::vector<core::ConversationKv> kv;
            CHECK_MSG(!v.s->running_state(v.s->positions(), true, rs).ok() && !v.s->save_cells(kv, kChunkAt).ok(), "%s: a half-advanced state was given to a cache", what);
            if (checkpoint) CHECK(v.mount(kChunkAt, state).ok());
            same(v.ask(ids, checkpoint ? kChunkAt : 0), want, what);
            slowest = std::max(slowest, s.seconds);
        }
    if (g_fail != failures_before) return;   // said above; the line below must not say the opposite
    std::printf("a pass of %d rows stopped before each of its %d layers: no dispatch after the stop, at most %d layers to wait for (%.3f s at worst on this device)\n", kLongRows, LAYERS,
                q4::kLayersAhead + 1, slowest);
}

}  // namespace

int main(int argc, char** argv) {
    synth::TempDir dir;
    g_path = write_small_model(dir.path);
    if (argc > 1 && std::string(argv[1]) == "stop") {
        stopped_inside_a_pass();
        std::printf("%zu replies bit-identical to a fresh session's\n", g_equal);
        return finish("op_session_cache_test stop");
    }
    const std::vector<int32_t> head = some(13, 1), one = head + some(9, 2), two = head + some(7, 3);   // two prompts with 13 tokens in common: a block of the index is open there
    prompt_cache(one, two);
    conversation_cache();
    failed_calls(one, two);
    std::printf("%zu replies bit-identical to a fresh session's\n", g_equal);
    return finish("op_session_cache_test");
}
