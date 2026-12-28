// tests/offload/op_session_draft_test.cpp - the hook of a model's own drafter (backend/op_drafter.hpp) through the session (model/op_session.hpp, draft_source.hpp), with a drafter that
// knows the text (watched_model.hpp), on a Vulkan device (lavapipe in the host build) over the pack of model_vulkan_test.
//
// The drafter takes the tokens of the model's last pass at every commit and drafts only where all it was given, and the anchor, stand in a text it knows. A row committed that was not kept,
// a row left out, a commit after the model ran again: each leaves it without a text, or against the hook's contract, and fails here. The reply is always the one without drafts, bit for bit.
//   * drafts right and wrong, greedy and sampled, and rounds that ask for none, during which the drafter still follows the text;
//   * after a checkpoint, a conversation from the cache or a failed call of the model it starts over, and drafts again once it has read enough;
//   * a drafter that fails in any of its calls costs its drafts until the next request, and nothing else; drafts outside the vocabulary and chances outside 0 to 1 never reach the server;
//   * a window that needs only the picks sends no logits to the host, and one row for a pick drawn again;
//   * the DFlash 2 drafter itself in the stand-in's place, made to know the text: some of its drafts right and some wrong, and the reply still the one without drafts;
//   * the same drafter in the model's own pack, opened and handed out by the model, with the default kernels and with every optional form of them this device runs.
// EQUAL here means equal, in every token and every byte of the model's state: this backend reads a window of drafts, a single token and a prompt with one and the same computation. (The CUDA
// engine reads long prompts with another one, so there a text may depend on how a prompt was read; --short-read.)
#include "dflash2_pack.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/op_session.hpp"
#include "basalt/model/op_start.hpp"
#include "basalt/models/qwen4a3b/dflash2_drafter.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "op_session_shared.hpp"
#include "taught_dflash2.hpp"
#include "watched_model.hpp"

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
namespace md = basalt::model;
namespace core = basalt::core;
using namespace tiny;

namespace {

constexpr int kNew = 24, kCells = 96;

std::string g_path;
struct Server {
    Env e;
    Watched model;
    KnowingDrafter* drafter = nullptr;
    std::unique_ptr<md::OpSession> s;
    explicit Server(int window, bool with_drafter = true, int block = 7, bool the_packs = false, bool every_option = false) {
        open_or_skip(e);
        q4::VulkanOptions o;
        o.expert_card_slots = E;
        o.max_cells = kCells;
        o.prefill_chunk = 8;
        o.rewind_windows = window > 1 ? 1 : 0;
        if (every_option) modelpack::every_option(o);
        else o.kernels_off = "all";   // the plain kernels, whatever the device's table of proven forms turns on (#2968)
        std::string why;
        if (the_packs) {
            basalt::offload::Pack pack;
            CHECK_MSG(basalt::offload::read_pack(g_path, modelpack::kProfile, pack, why), "the pack: %s", why.c_str());
            const q4::PackDrafter own = q4::read_pack_drafter(pack);
            CHECK_MSG(own.weights != nullptr, "the pack's drafter: %s", own.refused.c_str());
            q4::draft_with(o, own.weights);
        }
        CHECK_MSG(model.m.open(*e.dev, modelpack::kProfile, g_path, o, why), "open: %s", why.c_str());
        model.row_by_row = true;
        if (with_drafter) {
            auto d = std::make_unique<KnowingDrafter>(model);
            drafter = d.get();
            drafter->drafts_a_call = block;
            model.own = std::move(d);
        }
        s = std::make_unique<md::OpSession>(model, "tiny");
        s->set_window_rows(window);
        s->set_timed_drafts(false);   // drafts in every round that asks, whatever this device's times are (op_session_pace_test has the rounds without)
    }
    std::vector<uint8_t> checkpoint(int64_t pos) {
        core::RunningState rs;
        const md::Result r = s->running_state(pos, true, rs);
        CHECK_MSG(r.ok(), "the state at %lld: %s", (long long) pos, r.message.c_str());
        return rs.head;
    }
};

struct Reply {
    Ids tokens;
    std::vector<uint8_t> state;   // the model's, where the reply ends
    long windows = 0, asked = 0, answered = 0, drafts = 0, confirmed = 0;
    std::string why;
};

// the session's drafts after `anchor`, the token at `pos`, asked for as the server does
Ids session_drafts(Server& v, int32_t anchor, int64_t pos, Reply& r) {
    ++r.asked;
    const md::Result b = v.s->draft_begin(anchor, pos, v.s->max_window() - 1);
    CHECK_MSG(b.ok() || b.status == md::Status::NotImplemented, "draft_begin gave an error, which ends the engine: %s", b.message.c_str());
    if (!b.ok()) return {};
    ++r.answered;
    Ids ids((size_t) v.s->max_window() - 1);
    std::vector<float> chance(ids.size(), 9.0f);
    int n = -1;
    const md::Result g = v.s->draft_end(ids.data(), chance.data(), (int) ids.size(), n, {});
    CHECK_MSG(g.ok() && n >= 0 && n <= (int) ids.size(), "draft_end gave %d drafts (%s): an error ends the engine", n, g.message.c_str());
    ids.resize((size_t) std::clamp(n, 0, (int) ids.size()));
    for (size_t i = 0; i < ids.size(); ++i) {
        CHECK_MSG(ids[i] >= 0 && ids[i] < VOCAB, "a draft outside the vocabulary: %d", ids[i]);
        CHECK_MSG(chance[i] >= 0.0f && chance[i] <= 1.0f, "a chance outside 0 to 1: %g", (double) chance[i]);
    }
    return ids;
}

// one request as the server runs it: the logit bias first, the prompt from `from` on, then windows of the drafts the session gives, all of them, in rounds `draft(round)` says yes to
Reply ask(Server& v, const Ids& prompt, int from = 0, const Sampling* sp = nullptr, const std::function<bool(long)>& draft = {}) {
    Reply r;
    const auto good = [&](const md::Result& x) { if (!x.ok()) r.why = x.message; return x.ok(); };
    (void) v.s->set_logit_bias(nullptr);
    md::PrefillRequest p;
    p.tokens = prompt.data() + from;
    p.n_tokens = (int) prompt.size() - 1 - from;
    p.pos = from;
    if (p.n_tokens > 0 && !good(v.s->prefill_chunk(p))) return r;
    Ids window{prompt.back()};
    int64_t pos = (int64_t) prompt.size() - 1;
    while ((int) r.tokens.size() < kNew) {
        window.resize(std::min(window.size(), (size_t) kNew - r.tokens.size()));
        const int T = (int) window.size();
        Ids rows((size_t) T, -1);
        md::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = pos;
        (T > 1 ? d.row_tokens : d.next_token) = rows.data();
        Sampling w = sp != nullptr ? *sp : Sampling{};
        if (sp == nullptr) w.greedy = true;
        w.counter = (uint64_t) r.tokens.size();
        d.sampling = &w;
        if (!good(v.s->decode_window(d))) return r;
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == rows[(size_t) a]) ++a;
        r.tokens.insert(r.tokens.end(), rows.begin(), rows.begin() + a + 1);
        r.drafts += T - 1;
        r.confirmed += a;
        pos += a + 1;
        window.assign(1, rows[(size_t) a]);
        const long round = r.windows++;
        if (v.s->max_window() < 2 || (draft && !draft(round))) continue;
        window = window + session_drafts(v, rows[(size_t) a], pos, r);
    }
    r.state = v.checkpoint(pos);
    return r;
}

size_t g_same = 0;
void same(const Reply& got, const Reply& want, const char* what) {
    const bool ok = got.why.empty() && want.why.empty() && (int) got.tokens.size() == kNew && got.tokens == want.tokens && got.state == want.state;
    CHECK_MSG(ok, "%s: %s, the state at its end is %s %s", what, got.tokens == want.tokens ? "the same text" : "ANOTHER TEXT", got.state == want.state ? "the same" : "ANOTHER", got.why.c_str());
    g_same += ok;
}
// the drafter was told of every token kept and of no other
void followed(const Server& v, const char* what) {
    CHECK_MSG(v.drafter->broken.empty(), "%s: against the drafter's contract: %s", what, v.drafter->broken.c_str());
    CHECK_MSG(v.drafter->lost == 0, "%s: %ld times the drafter had read something that is not the text", what, v.drafter->lost);
}

struct Known { Ids prompt; Reply greedy, sampled; Sampling sp; };

void drafting(const Known& k) {
    Server v(8);
    v.drafter->texts = {k.prompt + k.greedy.tokens, k.prompt + k.sampled.tokens};
    CHECK(v.s->max_window() == 8 && v.s->max_lookup_window() == 8);
    const Reply right = ask(v, k.prompt);
    same(right, k.greedy, "every draft right");
    CHECK_MSG(right.confirmed == right.drafts && right.windows <= 1 + (kNew - 1 + 7) / 8, "%ld of %ld right drafts confirmed in %ld windows", right.confirmed, right.drafts, right.windows);
    CHECK_MSG(v.model.rows_sent == 0, "a greedy reply sent %ld rows of logits to the host", v.model.rows_sent);
    v.drafter->wrong_every = 3;
    const Reply wrong = ask(v, k.prompt);
    same(wrong, k.greedy, "every third draft wrong");
    CHECK(wrong.confirmed > 0 && wrong.confirmed < wrong.drafts);
    same(ask(v, k.prompt, 0, &k.sp), k.sampled, "sampled, every third draft wrong");
    // the policy may ask for no drafts for a long while: the drafter follows the text all the same
    const long before = v.drafter->begins;
    same(ask(v, k.prompt, 0, nullptr, [](long round) { return round % 5 == 4; }), k.greedy, "drafts in every fifth round");
    CHECK(v.drafter->begins > before);
    followed(v, "drafting");
    // a pick drawn again fetches its row alone
    int32_t t = -1;
    const long sent = v.model.rows_sent;
    std::vector<uint32_t> all((size_t) (VOCAB + 31) / 32, ~0u);
    Ids window = v.drafter->texts[0];
    window.assign(k.greedy.tokens.end() - 3, k.greedy.tokens.end());
    Ids rows(3, -1);
    md::DecodeRequest d;
    d.tokens = window.data();
    d.n_tokens = 3;
    d.pos = v.s->positions();
    d.row_tokens = rows.data();
    CHECK(v.s->decode_window(d).ok());
    CHECK(v.model.rows_sent == sent);
    CHECK_MSG(v.s->resample_row(1, all.data(), nullptr, t).ok() && t == rows[1] && v.model.rows_sent == sent + 1, "a pick drawn again: %d for %d, %ld rows sent", t, rows[1], v.model.rows_sent - sent);
    CHECK_MSG(v.s->resample_row(1, all.data(), nullptr, t).ok() && v.model.rows_sent == sent + 1, "the same row was sent twice");
}

// a thought picked greedily, then a sampled answer: the window in which the closing tag stands has rows that need their logits after one that did not
void greedy_thought(const Known& k) {
    Server plain(1, false), v(8);
    Sampling sp = k.sp;
    sp.think_temperature = 0.0f;
    sp.think_close_id = k.greedy.tokens[5];
    const Reply want = ask(plain, k.prompt, 0, &sp);
    CHECK_MSG(std::equal(want.tokens.begin(), want.tokens.begin() + 6, k.greedy.tokens.begin()) && want.tokens != k.greedy.tokens, "the thought is not greedy, or the answer is not sampled: the check could not fail");
    v.drafter->texts = {k.prompt + want.tokens};
    same(ask(v, k.prompt, 0, &sp), want, "a greedy thought, then a sampled answer");
    CHECK(v.model.rows_sent > 0 && v.model.rows_sent < kNew);
    followed(v, "a greedy thought");
}

void widths(const Known& k) {
    Server none(8, false);
    CHECK(none.s->max_window() == 8 && none.s->max_lookup_window() == 8);
    const Reply r = ask(none, k.prompt);
    same(r, k.greedy, "a model without a drafter");
    CHECK_MSG(r.answered == 0 && r.asked > 0, "a model without a drafter answered %ld of %ld requests for drafts", r.answered, r.asked);
    Server small(8, true, 3);   // a drafter of blocks of 3 in windows of 8: its own windows have 4 rows, a lookup's 8
    small.drafter->texts = {k.prompt + k.greedy.tokens};
    CHECK(small.s->max_window() == 4 && small.s->max_lookup_window() == 8);
    same(ask(small, k.prompt), k.greedy, "blocks of three");
    followed(small, "blocks of three");
    Server off(1);   // --spec 0: the drafter is left alone
    CHECK(off.s->max_window() == 1 && !off.s->draft_begin(1, 0, 1).ok());
}

// --spec 8 at the start: refused by name where the model keeps no undo of a window, and taken with a drafter of shorter blocks
int g_undo = 0, g_block = 0;
void starts() {
    md::register_op_model("tiny", "vulkan", [](basalt::backend::Device& device, md::OpModelRequest& req, std::string& err) -> std::unique_ptr<basalt::backend::OpModel> {
        auto m = std::make_unique<Watched>();
        q4::VulkanOptions o;
        o.expert_card_slots = E;
        o.max_cells = kCells;
        o.prefill_chunk = 8;
        o.rewind_windows = g_undo;
        if (!m->m.open(device, modelpack::kProfile, req.path, o, err)) return nullptr;
        auto d = std::make_unique<KnowingDrafter>(*m);
        d->drafts_a_call = g_block;
        m->own = std::move(d);
        return m;
    });
    const auto start = [&](int undo, int block, md::Started& out) {
        g_undo = undo;
        g_block = block;
        Env e;
        open_or_skip(e);
        md::ModelDesc desc;
        desc.arch = "tiny";
        desc.n_vocab = VOCAB;
        md::OpModelRequest req;
        req.path = g_path;
        req.window_rows = 8;
        return md::start_op_model(desc, "tiny", "vulkan", req, std::unique_ptr<basalt::backend::Backend>(std::move(e.backend)), std::unique_ptr<basalt::backend::Device>(std::move(e.dev)), out);
    };
    md::Started none, some;
    const md::Result no = start(0, 7, none);
    CHECK_MSG(no.status == md::Status::Refused && has(no.message, "--spec"), "--spec 8 without an undo: %s", no.ok() ? "taken" : no.message.c_str());
    const md::Result yes = start(1, 3, some);
    CHECK_MSG(yes.ok() && some.sessions.size() == 1 && some.sessions[0]->max_window() == 4 && some.sessions[0]->max_lookup_window() == 8, "--spec 8 with blocks of 3: %s", yes.message.c_str());
}

// where the text jumps the drafter starts over: no drafts until it has read min_context() positions, and none from what it read before
void jumps(const Known& k) {
    Server v(8), fresh(1, false);
    v.drafter->texts = {k.prompt + k.greedy.tokens};
    const int cut = (int) k.prompt.size() - 5;
    // a checkpoint between two parts of the prompt, another text in its place, and the checkpoint mounted
    md::PrefillRequest p;
    p.tokens = k.prompt.data();
    p.n_tokens = cut;
    CHECK(v.s->prefill_chunk(p).ok());
    const std::vector<uint8_t> at = v.checkpoint(cut);
    const Ids two = Ids(k.prompt.begin(), k.prompt.begin() + cut) + some(2, 77);
    const Reply want = ask(fresh, two);
    v.drafter->texts.push_back(two + want.tokens);
    same(ask(v, k.prompt, cut), k.greedy, "a prompt in two parts");
    CHECK(v.s->running_restored(cut, at.data()).ok());
    const long begins = v.drafter->begins, resets = v.drafter->resets;
    const Reply second = ask(v, two, cut);   // one token of the prompt is left to read
    same(second, want, "a prompt that shares its start");
    CHECK_MSG(v.drafter->resets == resets + 1 && second.answered < second.asked && v.drafter->begins > begins, "after a checkpoint: %ld of %ld answered, %ld starts over", second.answered, second.asked,
              v.drafter->resets - resets);
    // a conversation parked, another in its place, and the first back
    Ids held = two + Ids(want.tokens.begin(), want.tokens.end() - 1);
    const int64_t n = (int64_t) held.size();
    const std::vector<uint8_t> state = v.checkpoint(n);
    std::vector<core::ConversationKv> cells;
    CHECK(v.s->save_cells(cells, n).ok());
    const Ids other = some((int) n + 1, 5);   // as many positions as the first conversation: a drafter that kept its place would take one text for the other
    p.tokens = other.data();
    p.n_tokens = (int) n;
    CHECK(v.s->prefill_chunk(p).ok());
    CHECK(v.s->restore_cells(cells, n).ok() && v.s->running_restored(n, state.data()).ok() && v.s->set_history(held.data(), n).ok());
    const Ids third = held + some(9, 6);
    const Reply next = ask(fresh, third);
    v.drafter->texts.push_back(third + next.tokens);
    const Reply back = ask(v, third, (int) n);
    same(back, next, "a conversation back from the cache");
    CHECK_MSG(back.answered == back.asked && back.confirmed > 0, "after a turn of 8 tokens read it answered %ld of %ld", back.answered, back.asked);
    followed(v, "where the text jumps");
}

void model_failure(const Known& k) {
    Server v(8);
    v.drafter->texts = {k.prompt + k.greedy.tokens};
    const int passes = ((int) k.prompt.size() - 1 + 7) / 8;
    v.model.fail_in = passes + 2;   // the second window, which holds drafts
    const Reply broken = ask(v, k.prompt);
    CHECK_MSG(has(broken.why, "injected"), "the injected failure: %s", broken.why.c_str());
    same(ask(v, k.prompt), k.greedy, "the request after a failed window");
    followed(v, "after a failed window");
}

void drafter_failures(const Known& k) {
    int KnowingDrafter::* const calls[] = {&KnowingDrafter::fail_commit_in, &KnowingDrafter::fail_begin_in, &KnowingDrafter::fail_end_in, &KnowingDrafter::fail_reset_in};
    const char* const names[] = {"reading a window", "starting its drafts", "drafting", "starting over"};
    for (int i = 0; i < 4; ++i) {
        Server v(8);
        v.drafter->texts = {k.prompt + k.greedy.tokens};
        v.drafter->wrong_every = 4;
        if (i == 3) same(ask(v, k.prompt), k.greedy, "before it fails to start over");
        v.drafter->*calls[i] = i == 0 ? ((int) k.prompt.size() - 1 + 7) / 8 + 2 : i == 3 ? 1 : 2;
        const Reply r = ask(v, k.prompt);
        char what[96];
        std::snprintf(what, sizeof what, "a drafter that fails while %s", names[i]);
        same(r, k.greedy, what);
        CHECK_MSG(v.drafter->failures == 1 && r.answered < r.asked, "%s: %ld failures, %ld of %ld answered", what, v.drafter->failures, r.answered, r.asked);
        const Reply next = ask(v, k.prompt);
        same(next, k.greedy, "the request after it");
        CHECK_MSG(next.answered == next.asked && next.confirmed > 0, "%s: the next request got %ld of %ld answers", what, next.answered, next.asked);
        followed(v, what);
    }
    for (const KnowingDrafter::Junk junk : {KnowingDrafter::Junk::Token, KnowingDrafter::Junk::Chance}) {
        Server v(8);
        v.drafter->texts = {k.prompt + k.greedy.tokens};
        v.drafter->junk = junk;
        const Reply r = ask(v, k.prompt);
        same(r, k.greedy, junk == KnowingDrafter::Junk::Token ? "a draft outside the vocabulary" : "chances outside 0 to 1");
        CHECK(r.confirmed > 0);
    }
}

// ---- the DFlash 2 drafter itself behind the hook (models/qwen4a3b/dflash2_drafter.hpp), on the model's own device

Span bytes_on(basalt::backend::Device& d, const std::vector<uint8_t>& v, Dtype type, uint64_t count) {
    Span s;
    Outcome o = d.alloc(v.size(), false, s.buf);
    if (o.ok) o = d.upload(s.buf, 0, v.data(), v.size(), d.queue());
    CHECK_MSG(o.ok, "%s", o.why.c_str());
    s.count = count;
    s.dtype = type;
    return s;
}

struct WithDflash2 {   // a server whose model drafts with a taught DFlash 2 of another target's size, whose embedding is ones and whose head's rows are alike; the hidden states it reads are noise
    Server v{8, false};
    Span taps;
    WithDflash2(const dflash2_pack::Files& files, const Taught& t, const char* name) {
        namespace dp = dflash2_pack;
        basalt::backend::Device& d = v.model.device();
        std::vector<uint8_t> table((size_t) (dp::VOCAB * dp::N) * 2), head((size_t) (dp::VOCAB * (dp::N + 4)), 0);
        for (size_t i = 0; i < table.size(); i += 2) table[i + 1] = 0x3c;   // 1.0 in f16
        const Span embedding = bytes_on(d, table, Dtype::F16, table.size() / 2), plane = bytes_on(d, head, Dtype::U8, head.size());
        taps = upload_floats(d, random_floats((size_t) (16 * dp::N * dp::TAPS), -1.0f, 1.0f, 9));
        const std::string meta = t.pack.meta();
        core::Json j;
        std::string err;
        q4::Dflash2Weights w;
        auto pass = std::make_unique<q4::Dflash2Pass>();
        const core::FileRange section = files.section(std::string(name) + ".section", t.pack.section.data(), t.pack.section.size()), list = files.section(std::string(name) + ".list", t.listed.data(), t.listed.size() * 4);
        CHECK_MSG(core::parse_json(meta.data(), meta.size(), j, err) && w.open(j, section, list, {dp::N, dp::LAYERS_OF_TARGET, dp::VOCAB}, err) &&
                      pass->open(d, w, {embedding, plane, (int) dp::VOCAB}, err), "the taught drafter: %s", err.c_str());
        v.model.own = std::make_unique<q4::Dflash2Drafter>(std::move(pass), [this] { return q4::Dflash2Drafter::Rows{taps, v.model.pass.data()}; });
        v.s = std::make_unique<md::OpSession>(v.model, "tiny");
        v.s->set_window_rows(8);
        v.s->set_timed_drafts(false);
    }
};

void dflash2_itself(const Known& k) {
    const dflash2_pack::Files files;
    WithDflash2 greedy(files, Taught(k.prompt + k.greedy.tokens, kNew), "greedy"), sampled(files, Taught(k.prompt + k.sampled.tokens, kNew), "sampled");
    for (int again = 0; again < 2; ++again) {
        const Reply g = ask(greedy.v, k.prompt), s = ask(sampled.v, k.prompt, 0, &k.sp), other = ask(greedy.v, k.prompt, 0, &k.sp);
        same(g, k.greedy, "DFlash 2, greedy");
        same(s, k.sampled, "DFlash 2, sampled");
        same(other, k.sampled, "DFlash 2, sampled, taught another text");
        std::printf("DFlash 2 behind the hook: %ld of %ld drafts right (greedy), %ld of %ld (sampled), %ld of %ld (taught another text)\n", g.confirmed, g.drafts, s.confirmed, s.drafts, other.confirmed, other.drafts);
        CHECK_MSG(g.confirmed > 0 && g.confirmed < g.drafts && s.confirmed > 0 && s.confirmed < s.drafts, "the drafts were not both right and wrong");
        CHECK_MSG(g.answered == g.asked && s.answered == s.asked, "it answered %ld of %ld and %ld of %ld", g.answered, g.asked, s.answered, s.asked);
    }
}

// the drafter in the model's own pack, which the model opens and hands out itself, over the hidden states of its own passes
void from_the_pack(const std::filesystem::path& dir, Known k) {
    const std::string before = g_path;
    const char* name = "raised.basalt";   // the one name for all: a checkpoint holds the path of the pack it was made with, and the states are compared
    g_path = write_small_model(dir, name, raise_embeddings);
    {
        Server plain(1, false);
        k.greedy = ask(plain, k.prompt);
        k.sampled = ask(plain, k.prompt, 0, &k.sp);
    }
    for (const bool sampled : {false, true}) {
        const Reply& want = sampled ? k.sampled : k.greedy;
        const Taught t(k.prompt + want.tokens, kNew, N, VOCAB);
        g_path = write_small_model(dir, name, raise_embeddings, in_the_pack(t.pack, t.listed));
        for (const bool every_option : {false, true}) {   // the text to match is the default kernels', without drafts
            const std::string said = std::string("the pack's drafter, ") + (sampled ? "sampled" : "greedy") + (every_option ? ", every optional kernel" : "");
            const char* what = said.c_str();
            Server v(8, false, 0, true, every_option);
            CHECK_MSG(v.model.drafter() != nullptr && v.s->max_window() == 8, "%s: the model hands out no drafter", what);
            const std::string plan = v.e.dev->describe_plan();
            CHECK_MSG(has(plan, "expert_rows=8") == every_option && has(plan, "hazard_barriers=1") == every_option, "%s: the kernels in force are %s", what, plan.c_str());
            for (int again = 0; again < 2; ++again) {
                const Reply r = ask(v, k.prompt, 0, sampled ? &k.sp : nullptr);
                same(r, want, what);
                std::printf("%s: %ld of %ld drafts right in %ld windows\n", what, r.confirmed, r.drafts, r.windows);
                CHECK_MSG(r.answered == r.asked && r.confirmed > 0 && r.confirmed < r.drafts, "%s: it answered %ld of %ld times, %ld of %ld drafts right", what, r.answered, r.asked, r.confirmed, r.drafts);
            }
        }
    }
    g_path = before;
}

// the rows of a verify window a start chooses for itself (models/qwen4a3b/op_options.hpp): the decision's own arguments force them, and the text is the one without drafts
void chosen_rows(const Known& k) {
    q4::Sizing place;   // the placement with the drafter and without it: the same
    place.ok = true;
    place.opt.expert_card_slots = E;
    place.opt.max_cells = kCells;
    place.opt.prefill_chunk = 8;
    place.mem.resident_layers = 4;
    q4::DrafterHere drafter;
    drafter.runs = true;
    const q4::SpecChoice c = q4::choose_spec_rows(basalt::backend::DeviceKind::Discrete, false, 0, drafter, place, place);
    CHECK_MSG(c.ok && c.rows == q4::kProgramSpecRows, "the rows the start chooses: %d", c.rows);
    Server v(c.rows);   // the rows the decision chose, and a drafter that knows the text
    v.drafter->texts = {k.prompt + k.greedy.tokens};
    CHECK_MSG(v.s->max_window() == c.rows, "the window is %d rows, the decision chose %d", v.s->max_window(), c.rows);
    const Reply r = ask(v, k.prompt);
    same(r, k.greedy, "the rows the start chose");
    CHECK_MSG(r.confirmed > 0, "no draft was confirmed in %ld windows", r.windows);
    Server plain(1, false);
    same(ask(plain, k.prompt), k.greedy, "one row a window");
}

}  // namespace

int main() {
    synth::TempDir dir;
    g_path = write_small_model(dir.path);
    Known k;
    k.prompt = some(19, 3);
    k.sp.greedy = false;
    k.sp.temperature = 1.3f;
    k.sp.top_k = 60;
    k.sp.seed = 5;
    {
        Server plain(1, false);
        k.greedy = ask(plain, k.prompt);
        k.sampled = ask(plain, k.prompt, 0, &k.sp);
        CHECK(k.greedy.why.empty() && k.sampled.why.empty() && k.greedy.tokens != k.sampled.tokens);
    }
    drafting(k);
    greedy_thought(k);
    widths(k);
    chosen_rows(k);
    starts();
    jumps(k);
    model_failure(k);
    drafter_failures(k);
    dflash2_itself(k);
    from_the_pack(dir.path, k);
    std::printf("%zu replies equal to the one without drafts (text, state)\n", g_same);
    return finish("op_session_draft_test");
}
