// tests/offload/op_session_window_test.cpp - verify windows with oracle drafts: the window of a backend's session (model/op_session.hpp) without any drafter in the way, on a Vulkan device
// (lavapipe in the host build) over the pack of model_vulkan_test.
//
// The text without drafts is made first. Then the same request runs in windows of 2, 4 and 8 rows whose drafts are taken from that text: all right, every k-th one wrong, or tokens at
// random; the drafts a window's picks confirm are kept and the next window starts after them, as the server does it (src/program/serve/decode_loop.hpp, slot_window.cpp). It must be the
// request without drafts BIT FOR BIT: the text, the logits of every row kept, and the model's running state where it ends. Greedy, sampled, with penalties, a logit bias and the thinking
// temperature (whose closing tag may stand anywhere in a window, confirmed or not), and with picks drawn again under a mask, as a grammar does; the K/V in fp16 and int8.
// Nothing is read twice: the model is never reset, and it reads the windows' rows and nothing else.
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/op_session.hpp"
#include "watched_model.hpp"

#include <cstring>

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
namespace md = basalt::model;
using namespace tiny;

namespace {

constexpr int kNew = 26, kCells = 64;
using Ids = std::vector<int32_t>;

struct Server {
    Env e;
    Watched model;
    std::unique_ptr<md::OpSession> s;
    Server(const std::string& path, int window, int windows_kept, bool int8) {
        open_or_skip(e);
        q4::VulkanOptions o;
        o.expert_card_slots = E;
        o.max_cells = kCells;
        o.prefill_chunk = 8;
        o.rewind_windows = windows_kept;
        o.kv_int8 = int8;
        std::string why;
        CHECK_MSG(model.m.open(*e.dev, modelpack::kProfile, path, o, why), "open: %s", why.c_str());
        s = std::make_unique<md::OpSession>(model, "tiny");
        s->set_window_rows(window);
    }
};

// what a request asks for, beside its prompt
struct Asked {
    const char* name = "";
    basalt::kernels::SamplerParams sp;
    std::vector<float> bias;
    int32_t redraw = -1;   // a pick of this token is drawn again with it banned, as the server does for a grammar
};
struct Text { Ids tokens; std::vector<std::vector<float>> logits; std::vector<uint8_t> state; long windows = 0, drafts = 0, confirmed = 0, read = 0; bool ok = true; };

// `draft(i)` is the draft of the i-th token of the reply
Text run(Server& v, const Ids& prompt, const Asked& q, int width, const std::function<int32_t(int)>& draft) {
    Text x;
    const auto good = [&](const md::Result& r, const char* what) {
        CHECK_MSG(r.ok(), "%s, %s: %s", q.name, what, r.message.c_str());
        return x.ok = x.ok && r.ok();
    };
    (void) v.s->set_logit_bias(q.bias.empty() ? nullptr : q.bias.data());
    md::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = (int) prompt.size() - 1;
    if (!good(v.s->prefill_chunk(p), "the prompt")) return x;
    const long before = v.model.read, resets = v.model.resets;
    Ids consumed(prompt.begin(), prompt.end() - 1);
    int32_t anchor = prompt.back();
    int64_t pos = (int64_t) prompt.size() - 1;
    const int history = q.sp.penalty_last_n;
    while ((int) x.tokens.size() < kNew) {
        const int made = (int) x.tokens.size(), T = std::min(width, kNew - made);
        Ids window((size_t) T), rows((size_t) T, -1), tails((size_t) (T * std::max(history, 1)));
        window[0] = anchor;
        for (int i = 1; i < T; ++i) window[(size_t) i] = draft(made + i - 1);
        md::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = pos;
        (T > 1 ? d.row_tokens : d.next_token) = rows.data();
        basalt::kernels::SamplerParams sp = q.sp;
        sp.counter = (uint64_t) made;
        d.sampling = &sp;
        if (history > 0) {
            basalt::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T, history, tails.data());
            d.history = tails.data();
            d.history_len = history;
        }
        if (!good(v.s->decode_window(d), "a window")) return x;
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == rows[(size_t) a]) ++a;
        for (int i = 0; i <= a; ++i)   // the first pick the "grammar" refuses is drawn again under its mask, and the window ends there
            if (rows[(size_t) i] == q.redraw) {
                std::vector<uint32_t> mask((size_t) (VOCAB + 31) / 32, ~0u);
                mask[(size_t) q.redraw >> 5] &= ~(1u << (q.redraw & 31));
                if (!good(v.s->resample_row(i, mask.data(), nullptr, rows[(size_t) i]), "a pick drawn again")) return x;
                a = i;
                break;
            }
        for (int i = 0; i <= a; ++i) {
            std::vector<float> l((size_t) VOCAB);
            if (!good(v.s->copy_logits(i, l.data()), "a kept row's logits")) return x;
            x.logits.push_back(l);
            x.tokens.push_back(rows[(size_t) i]);
            consumed.push_back(window[(size_t) i]);
        }
        ++x.windows;
        x.drafts += T - 1;
        x.confirmed += a;
        anchor = rows[(size_t) a];
        pos += a + 1;
    }
    x.read = v.model.read - before;
    basalt::core::RunningState rs;   // the turn's checkpoint, which the server takes where the reply ends: less the last window's rows that were not kept
    if (good(v.s->running_state(pos, true, rs), "the checkpoint at the reply's end")) x.state = rs.head;
    CHECK_MSG(v.model.resets == resets, "%s: the model was reset and read everything again", q.name);
    CHECK_MSG(x.read == x.windows + x.drafts, "%s: the model read %ld tokens in windows of %ld", q.name, x.read, x.windows + x.drafts);
    return x;
}

size_t g_same = 0;
void same(const Text& got, const Text& want, const char* name, const std::string& how) {
    size_t apart = 0, first = (size_t) kNew;
    for (size_t i = 0; i < std::min(got.tokens.size(), want.tokens.size()); ++i) {
        if (got.tokens[i] != want.tokens[i]) first = std::min(first, i);
        for (size_t t = 0; t < want.logits[i].size(); ++t) apart += std::memcmp(&got.logits[i][t], &want.logits[i][t], 4) != 0;
    }
    const bool ok = got.ok && want.ok && got.tokens == want.tokens && apart == 0 && got.state == want.state;
    CHECK_MSG(ok, "%s, %s: %s, %zu logits of the kept rows differ, the state at its end is %s", name, how.c_str(),
              got.tokens == want.tokens ? "the same text" : ("ANOTHER TEXT from token " + std::to_string(first)).c_str(), apart, got.state == want.state ? "the same" : "ANOTHER");
    g_same += ok;
}

// one of each kind of request; the closing tag and the tokens banned or drawn again are the model's own picks
std::vector<Asked> requests(Server& plain, const Ids& prompt) {
    std::vector<Asked> asked;
    Asked q;
    q.name = "greedy";
    q.sp.greedy = true;
    asked.push_back(q);
    const Text greedy = run(plain, prompt, q, 1, {});
    q.name = "sampled";
    q.sp.greedy = false;
    q.sp.temperature = 1.4f;
    q.sp.top_k = 60;
    q.sp.seed = 11;
    asked.push_back(q);
    Asked thinking = q;
    q.name = "sampled with penalties";
    q.sp.penalty_last_n = 12;
    q.sp.penalty_repeat = 1.4f;
    q.sp.penalty_freq = 0.3f;
    asked.push_back(q);
    q = asked[0];
    q.name = "greedy with a logit bias";
    q.bias.assign((size_t) VOCAB, 0.0f);
    q.bias[(size_t) greedy.tokens[0]] = -100.0f;
    q.bias[(size_t) greedy.tokens[3]] = 0.7f;
    asked.push_back(q);
    // a thought sampled hot, whose closing tag is one of its own picks, then a greedy answer
    thinking.sp.think_temperature = 3.0f;
    thinking.sp.top_k = 200;
    thinking.sp.think_close_id = 999;
    thinking.sp.greedy = true;
    const Text thought = run(plain, prompt, thinking, 1, {});
    thinking.name = "a thought, then a greedy answer";
    thinking.sp.think_close_id = thought.tokens[9];
    asked.push_back(thinking);
    CHECK_MSG(run(plain, prompt, thinking, 1, {}).tokens != thought.tokens, "the closing tag changes nothing: the next check could not fail");
    // the same, but the closing tag is drawn again wherever it comes: the thought goes on
    thinking.name = "a thought whose closing tag is drawn again";
    thinking.redraw = thinking.sp.think_close_id;
    asked.push_back(thinking);
    q = asked[0];
    q.name = "greedy, one token drawn again";
    q.redraw = greedy.tokens[5];
    asked.push_back(q);
    return asked;
}

// the request with the oracle's drafts: all right, every k-th wrong, at random, and a closing tag where none is
void drafts(Server& drafted, const Ids& prompt, const Asked& a, const Text& want, int width, bool int8) {
    const auto truth = [&](int i) { return i < (int) want.tokens.size() ? want.tokens[(size_t) i] : 0; };
    const std::string rows = std::string(int8 ? "int8, " : "fp16, ") + "windows of " + std::to_string(width) + ", ";
    const Text right = run(drafted, prompt, a, width, truth);
    same(right, want, a.name, rows + "every draft right");
    if (a.redraw < 0) CHECK_MSG(right.confirmed == right.drafts && right.windows == (kNew + width - 1) / width, "%s: %ld of %ld right drafts were confirmed", a.name, right.confirmed, right.drafts);
    for (const int k : {1, 3}) same(run(drafted, prompt, a, width, [&](int i) { return i % k == k - 1 ? truth(i) ^ 1 : truth(i); }), want, a.name, rows + "draft " + std::to_string(k) + " of " + std::to_string(k) + " wrong");
    std::mt19937 any((uint32_t) width);
    const Text random = run(drafted, prompt, a, width, [&](int) { return (int32_t) (any() % VOCAB); });
    same(random, want, a.name, rows + "drafts at random");
    CHECK_MSG(random.confirmed < random.drafts, "%s: drafts at random were all confirmed", a.name);
    // a wrong closing tag among the drafts: a row after it is picked as in the answer, and dropped
    if (a.sp.think_close_id >= 0 && a.sp.think_close_id < VOCAB)
        same(run(drafted, prompt, a, width, [&](int i) { return i % 3 == 1 ? a.sp.think_close_id : truth(i); }), want, a.name, rows + "the closing tag drafted where it is not");
}

}  // namespace

int main() {
    synth::TempDir dir;
    const std::string path = write_small_model(dir.path);
    std::mt19937 rng(9);
    Ids prompt(14);
    for (int32_t& t : prompt) t = (int32_t) (rng() % VOCAB);

    {   // no window where rows cannot be taken back: a drafter would find no room, never a session that reads everything again
        Server none(path, 8, 0, false);
        CHECK(none.s->max_window() == 1 && none.s->max_lookup_window() == 1 && !none.s->copy_drafts() && none.s->max_verify_window() == 8);
        Server some(path, 5, 1, false), wide(path, 32, 1, false);
        CHECK(some.s->max_window() == 5 && some.s->max_lookup_window() == 5 && some.s->copy_drafts() && wide.s->max_window() == 8);
    }
    for (const bool int8 : {false, true}) {
        Server plain(path, 1, 0, int8), drafted(path, 8, 1, int8);
        drafted.model.row_by_row = !int8;   // rows of logits fetched one by one, or all at once: the same bits
        std::vector<Asked> asked = requests(plain, prompt);
        if (int8) asked = {asked[0], asked[4]};   // the form of the K/V changes the cells alone: greedy and the thought, at the widest window
        for (const Asked& a : asked) {
            const Text want = run(plain, prompt, a, 1, {});
            for (const int width : int8 ? std::vector<int>{8} : std::vector<int>{2, 4, 8}) drafts(drafted, prompt, a, want, width, int8);
        }
    }
    std::printf("%zu drafted replies bit-identical to the one without drafts (text, kept rows' logits, state)\n", g_same);
    return finish("op_session_window_test");
}
