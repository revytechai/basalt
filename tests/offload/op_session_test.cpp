// tests/offload/op_session_test.cpp - the serving session of a model on a backend (model/op_session.hpp), through the real ModelSession interface, on a Vulkan device
// (lavapipe in the host build), over the pack of model_vulkan_test written to disk.
//
// The model is started the way the program starts it (model/op_start.hpp: a factory registered under an architecture and the backend's name, a Started with one session),
// and the session is driven as generate drives it: the prompt but its last token by prefill_chunk, the last by decode_window with next_token, then one token a window.
//   * greedy: the tokens are those of the model run directly (VulkanModel::step), and the logits of a window are the model's own;
//   * a second request at position 0 resets the model and gives the same text; a request at an earlier position is placed by reset and replay of the kept tokens, one past the
//     next position is refused, naming the unknown positions;
//   * sampled: the pick of every window is the backends' reference sampler over the window's own logits (Philox at seed and counter), the same text twice from one seed, another
//     seed another text, top_k 1 the greedy text; the counter advances the draws a token apart;
//   * what this session does not do is a named refusal: a request's own bias or mask array, the narrow list's stages without it, images, a position past the cache.
#include "basalt/backend/sampler_reference.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/model/op_session.hpp"
#include "basalt/model/op_start.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "program/serve/prompt_window.hpp"
#include "watched_model.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <cstdio>
#include <cstring>

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
namespace bk = basalt::backend;
namespace md = basalt::model;
using namespace tiny;

namespace {

using Sampling = basalt::kernels::SamplerParams;

constexpr int kPrompt = 4, kGenerate = 10, kMaxCells = 32;
constexpr int kPromptIds[kPrompt] = {17, 201, 33, 5};
std::vector<int32_t> the_prompt() { return std::vector<int32_t>(kPromptIds, kPromptIds + kPrompt); }

q4::VulkanOptions options() {
    q4::VulkanOptions o;
    o.expert_card_slots = E;     // every expert on the card: the placement the program starts with
    o.max_cells = kMaxCells;
    o.prefill_chunk = 4;          // the prompt in one layer pass of up to 4 rows
    return o;
}

// the factory of this test: the tiny pack's profile, as the program's factory for the real one (src/models/qwen4a3b/op_factory.cpp)
std::unique_ptr<bk::OpModel> make_tiny(bk::Device& device, md::OpModelRequest& req, std::string& err) {
    auto m = std::make_unique<q4::VulkanModel>();
    if (!m->open(device, modelpack::kProfile, req.path, options(), err)) return nullptr;
    req.notes.push_back("tiny model open");
    return m;
}

struct Run {
    std::vector<int> tokens;                 // the token picked at each window, the first from the prompt's last token
    std::vector<std::vector<float>> logits;  // the logits each window gave
    std::string why;
    bool ok = true;
    md::Status status = md::Status::Ok;      // the last call's
};

// the model run directly on its own device, a step a token: `tokens`, then `more` greedy picks after them. A row for each step.
Run direct(const std::string& path, const std::vector<int32_t>& tokens, int more) {
    Run r;
    Env e;
    open_or_skip(e);
    q4::VulkanModel model;
    r.ok = model.open(*e.dev, modelpack::kProfile, path, options(), r.why);
    CHECK_MSG(r.ok, "open: %s", r.why.c_str());
    for (int i = 0; r.ok && i < (int) tokens.size() + more; ++i) {
        std::vector<float> lg;
        int pick = 0;
        r.ok = model.step(i < (int) tokens.size() ? tokens[(size_t) i] : r.tokens.back(), &lg, pick, r.why);
        CHECK_MSG(r.ok, "%s", r.why.c_str());
        r.tokens.push_back(pick);
        r.logits.push_back(lg);
    }
    return r;
}

// one request as generate drives it: the prompt but its last token, then the windows; `sp` null is greedy
Run drive(md::ModelSession& s, const Sampling* sp, int n_new, const std::vector<int32_t>& prompt = the_prompt(), int stop_after = -1) {
    Run r;
    const int n_prompt = (int) prompt.size();
    md::PrefillRequest pr;
    pr.tokens = prompt.data();
    pr.n_tokens = n_prompt - 1;
    pr.pos = 0;
    md::Result res = pr.n_tokens > 0 ? s.prefill_chunk(pr) : md::Result{};
    if (!res.ok()) { r.ok = false; r.why = res.message; r.status = res.status; return r; }
    int32_t token = prompt.back();
    int64_t pos = n_prompt - 1;
    Sampling window = sp != nullptr ? *sp : Sampling{};
    for (int i = 0; i < n_new; ++i) {
        std::vector<float> lg((size_t) VOCAB);
        int32_t next = -1;
        if (stop_after >= 0 && i >= stop_after) break;   // a cancelled request: the caller stops asking
        md::DecodeRequest dr;
        dr.tokens = &token;
        dr.n_tokens = 1;
        dr.pos = pos;
        dr.next_token = &next;
        dr.logits = lg.data();
        if (sp != nullptr) {
            window.counter = (uint64_t) i;   // generate's rule: window k draws token number k
            dr.sampling = &window;
        }
        res = s.decode_window(dr);
        if (!res.ok()) { r.ok = false; r.why = res.message; r.status = res.status; return r; }
        r.tokens.push_back(next);
        r.logits.push_back(lg);
        token = next;
        ++pos;
    }
    return r;
}

int argmax(const std::vector<float>& l) { return (int) (std::max_element(l.begin(), l.end()) - l.begin()); }
int runner_up(const std::vector<float>& l, int banned) {   // the largest of the others, ties to the lower id
    int best = -1;
    for (int v = 0; v < VOCAB; ++v)
        if (v != banned && (best < 0 || l[(size_t) v] > l[(size_t) best])) best = v;
    return best;
}

// how far `got` is from `want`, and the size of `want`
struct Apart {
    double worst = 0, scale = 1e-30;
    void add(const std::vector<float>& want, const std::vector<float>& got) {
        for (size_t j = 0; j < want.size(); ++j) {
            scale = std::max(scale, (double) std::fabs(want[j]));
            worst = std::max(worst, (double) std::fabs(want[j] - got[j]));
        }
    }
    double relative() const { return worst / scale; }
};

Sampling sampled() {
    Sampling sp;
    sp.greedy = false;
    sp.temperature = 1.2f;
    sp.top_k = 40;
    sp.top_p = 0.95f;
    sp.seed = 7;
    return sp;
}

// the picks of `r` that are the reference sampler's over the window's own logits
int follows_reference(const Run& r, const Sampling& sp) {
    bk::SamplerParams bp;
    std::string why;
    CHECK(md::backend_sampler_params(sp, bp, why));
    int equal = 0;
    for (size_t i = 0; i < r.tokens.size(); ++i) {
        bp.counter = (uint64_t) i;   // the draw of window i
        // the penalties count the history the window was given: these windows pass none, so a penalty window sees nothing, as the engine's does without one
        equal += r.tokens[i] == bk::sample_reference(r.logits[i].data(), VOCAB, nullptr, 0, bp, 0, &why);
    }
    return equal;
}

// ---- the start, as the program makes it
bool start(const std::string& path, md::Started& started) {
    md::register_op_model("tiny", "vulkan", make_tiny);
    CHECK(md::find_op_model("tiny", "vulkan") != nullptr);
    CHECK(md::find_op_model("tiny", "cuda") == nullptr);
    CHECK(md::find_op_model("other", "vulkan") == nullptr);
    Env e;
    open_or_skip(e);
    md::ModelDesc desc;
    desc.arch = "tiny";
    desc.n_vocab = VOCAB;
    md::OpModelRequest req;
    req.path = path;
    const md::Result r = md::start_op_model(desc, "tiny", "vulkan", req, std::unique_ptr<bk::Backend>(std::move(e.backend)), std::unique_ptr<bk::Device>(std::move(e.dev)), started);
    CHECK_MSG(r.ok(), "start: %s", r.message.c_str());
    if (!r.ok()) return false;
    CHECK(started.sessions.size() == 1 && started.model && started.model->desc().n_vocab == VOCAB);
    CHECK(!req.notes.empty());
    CHECK(started.sessions.front()->max_window() == 1);
    // a start with no factory is a named refusal, and a start without a device too
    md::Started none;
    md::OpModelRequest r2;
    const md::Result a = md::start_op_model(desc, "nothing", "vulkan", r2, nullptr, nullptr, none);
    CHECK_MSG(!a.ok() && a.message.find("nothing") != std::string::npos && a.message.find("vulkan") != std::string::npos, "no factory: %s", a.message.c_str());
    const md::Result b = md::start_op_model(desc, "tiny", "vulkan", r2, nullptr, nullptr, none);
    CHECK_MSG(!b.ok() && b.message.find("device") != std::string::npos, "no device: %s", b.message.c_str());
    return true;
}

// ---- greedy, through prefill_chunk and decode_window: the model's own text
void greedy_text(md::ModelSession& s, const Run& greedy, const std::string& path) {
    const Run steps = direct(path, the_prompt(), kGenerate - 1);
    CHECK_MSG(steps.ok && greedy.ok && greedy.tokens == std::vector<int>(steps.tokens.begin() + kPrompt - 1, steps.tokens.end()), "the session's greedy text is not the model's own");
    if (!steps.ok || !greedy.ok) return;
    Apart d;
    for (size_t i = 0; i < greedy.logits.size(); ++i) d.add(steps.logits[i + kPrompt - 1], greedy.logits[i]);
    std::printf("greedy: %d tokens equal the model's; logits differ from its own steps by %.3g of the largest %.3g (the prompt went through a batched layer pass)\n", kGenerate, d.worst, d.scale);
    CHECK_MSG(d.relative() <= 1e-4, "the session's logits differ from the model's by %.3g", d.relative());
    // copy_logits: the last window's row 0; any other row is refused
    std::vector<float> out((size_t) VOCAB);
    CHECK(s.copy_logits(0, out.data()).ok() && out == greedy.logits.back());
    CHECK(!s.copy_logits(1, out.data()).ok());
}

// ---- a second request from position 0 resets the model; one from an earlier position is placed there
void positions(md::ModelSession& s, const Run& greedy) {
    const Run again = drive(s, nullptr, kGenerate);
    CHECK_MSG(again.ok && again.tokens == greedy.tokens, "a second request from position 0 gives another text (%s)", again.why.c_str());
    // a request that starts at an earlier position (prefix reuse): the session places it by reset and replay of the tokens it kept, so the window at position kPrompt - 1
    // gives the first token of the text again; past the next position is refused, for the positions between are unknown
    int32_t last = kPromptIds[kPrompt - 1], next = -1;
    md::DecodeRequest dr;
    dr.tokens = &last;
    dr.n_tokens = 1;
    dr.pos = kPrompt - 1;
    dr.next_token = &next;
    const md::Result at_prefix = s.decode_window(dr);
    CHECK_MSG(at_prefix.ok() && next == greedy.tokens[0], "a window at an earlier position (%s): token %d, the text's first is %d", at_prefix.message.c_str(), next, greedy.tokens[0]);
    dr.pos = 40;
    const md::Result gap = s.decode_window(dr);
    CHECK_MSG(!gap.ok() && gap.message.find("unknown") != std::string::npos, "a window past the next position: %s", gap.message.c_str());
    const Run recovered = drive(s, nullptr, 3);    // and the session goes on: position 0 resets
    CHECK_MSG(recovered.ok && std::equal(recovered.tokens.begin(), recovered.tokens.end(), greedy.tokens.begin()), "after a refusal: %s", recovered.why.c_str());
}

// ---- sampled: the reference sampler over the window's own logits
void sampled_text(md::ModelSession& s, const Run& greedy) {
    const Sampling sp = sampled();
    const Run a = drive(s, &sp, kGenerate);
    CHECK_MSG(a.ok, "sampled: %s", a.why.c_str());
    if (!a.ok) return;
    const int equal = follows_reference(a, sp);
    CHECK_MSG(equal == kGenerate, "%d of %d picks are the reference sampler's over their window's logits", equal, kGenerate);
    int differs_from_greedy = 0;
    for (int i = 0; i < kGenerate; ++i) differs_from_greedy += a.tokens[(size_t) i] != greedy.tokens[(size_t) i];
    const Run b = drive(s, &sp, kGenerate);
    CHECK_MSG(b.ok && b.tokens == a.tokens, "one seed gave two texts");
    Sampling other = sp;
    other.seed = 8;
    const Run c = drive(s, &other, kGenerate);
    CHECK_MSG(c.ok && c.tokens != a.tokens, "another seed gave the same text (a falsifier of the draw)");
    Sampling one = sp;
    one.top_k = 1;
    const Run d = drive(s, &one, kGenerate);
    CHECK_MSG(d.ok && d.tokens == greedy.tokens, "top_k 1 is not the greedy text");
    std::printf("sampled: %d of %d picks follow the reference sampler; %d differ from greedy; the same seed gives the same text, another seed another\n", equal, kGenerate, differs_from_greedy);
    CHECK_MSG(differs_from_greedy > 0, "the sampled text equals the greedy one: the temperature draws nothing");
    // a request that names no seed, as serve sends it: SamplerParams::draw_drafts is leave to draw drafts (src/program/serve/request_prefill.cpp), and with none drawn the text is
    // the seed's own, greedy or sampled. Drafts that were drawn (n_drawn) are refused by name.
    Sampling leave = sp;
    leave.draw_drafts = true;
    const Run drawn = drive(s, &leave, kGenerate);
    CHECK_MSG(drawn.ok && drawn.tokens == a.tokens, "a sampled request without a seed: %s", drawn.ok ? "another text than the seed's" : drawn.why.c_str());
    Sampling plain;
    plain.greedy = true;
    plain.draw_drafts = true;
    const Run picked = drive(s, &plain, kGenerate);
    CHECK_MSG(picked.ok && picked.tokens == greedy.tokens, "a greedy request without a seed: %s", picked.ok ? "not the greedy text" : picked.why.c_str());
    leave.n_drawn = 1;
    const Run refused = drive(s, &leave, 1);
    CHECK_MSG(!refused.ok && refused.why.find("speculative") != std::string::npos, "drawn drafts were not refused by name: %s", refused.why.c_str());
    CHECK_MSG(refused.status == md::Status::Refused, "a refused sampler ends the server: only Status::Refused ends the request alone");
}

// ---- what the server asks of a session before it takes a request: a logit bias in a slot (every served request runs in one), and the rows of a scoring window (score=, ppl=)
void server_asks(md::ModelSession& s) {
    CHECK_MSG(s.slot_logit_bias(), "the server refuses every request with a logit bias in a slot");
    const size_t entries = basalt::program::serve::draft_entries(s.max_window(), s.max_verify_window(), 1);
    CHECK_MSG(entries + 1 >= (size_t) s.max_verify_window(), "a scoring window of %d rows reads past the %zu draft entries the server keeps", s.max_verify_window(), entries);
    CHECK(basalt::program::serve::draft_entries(8, 0, 1) == 8 && basalt::program::serve::draft_entries(8, 8, 1) == 8 && basalt::program::serve::draft_entries(1, 0, 6) == 6);
}

// ---- every sampling option the engine's chain takes is served: top_k beyond the narrow list, top_p, min_p, penalties, the narrow list's own stages
void sampling_options(md::ModelSession& s) {
    const Sampling sp = sampled();
    std::vector<std::pair<std::string, Sampling>> variants;
    Sampling x = sp;
    x.top_k = 200; variants.push_back({"top_k 200 (above the narrow list)", x});
    x = sp; x.top_k = 0; variants.push_back({"top_k 0 (the whole row)", x});
    x = sp; x.top_p = 0.5f; x.min_p = 0.05f; variants.push_back({"top_p and min_p", x});
    x = sp; x.penalty_last_n = 8; x.penalty_repeat = 1.2f; x.penalty_freq = 0.1f; x.penalty_present = 0.1f; variants.push_back({"penalties", x});
    x = sp; x.top_a = 0.1f; x.typical_p = 0.9f; variants.push_back({"top_a and typical on the narrow list", x});
    x = sp; x.dyna_low = 0.5f; x.dyna_high = 1.5f; x.smooth_factor = 0.3f; variants.push_back({"dynamic temperature and smoothing", x});
    for (const auto& [name, v] : variants) {
        const Run a1 = drive(s, &v, 6), a2 = drive(s, &v, 6);
        CHECK_MSG(a1.ok && a2.ok && a1.tokens == a2.tokens, "%s: %s", name.c_str(), a1.ok ? "two runs differ" : a1.why.c_str());
        if (!a1.ok) continue;
        const int equal = follows_reference(a1, v);
        CHECK_MSG(equal == 6, "%s: only %d of 6 picks follow the reference sampler", name.c_str(), equal);
    }
    std::printf("sampling: %zu option sets, each equal to the reference sampler over its windows' logits\n", variants.size());
}

// ---- penalties count the history the window is given (the server passes the tokens before the pick): a window with a history draws as the reference sampler does over it
void penalties(md::ModelSession& s) {
    Sampling pen;   // on a greedy request they take the host's pick over the logits too
    pen.greedy = true;
    pen.penalty_last_n = 8;
    pen.penalty_repeat = 1.3f;
    const Run p = drive(s, &pen, 3);
    CHECK_MSG(p.ok, "a greedy request with penalties: %s", p.why.c_str());

    const std::vector<int32_t> prompt = {17, 201, 33, 5, 17, 33};
    pen = sampled();
    pen.penalty_last_n = 8;
    pen.penalty_repeat = 2.0f;
    pen.penalty_freq = 0.5f;
    pen.penalty_present = 0.5f;
    md::PrefillRequest pr;
    pr.tokens = prompt.data();
    pr.n_tokens = (int) prompt.size() - 1;
    pr.pos = 0;
    CHECK(s.prefill_chunk(pr).ok());
    std::vector<float> lg((size_t) VOCAB);
    int32_t next = -1, last = prompt.back();
    md::DecodeRequest dr;
    dr.tokens = &last;
    dr.n_tokens = 1;
    dr.pos = (int64_t) prompt.size() - 1;
    dr.next_token = &next;
    dr.logits = lg.data();
    dr.sampling = &pen;
    dr.history = prompt.data();
    dr.history_len = (int) prompt.size();
    CHECK(s.decode_window(dr).ok());
    bk::SamplerParams bp;
    std::string why;
    CHECK(md::backend_sampler_params(pen, bp, why));
    const int with_history = bk::sample_reference(lg.data(), VOCAB, prompt.data(), (int) prompt.size(), bp, 0, &why);
    CHECK_MSG(next == with_history, "a window with a history: the pick is %d, the reference sampler over the history gives %d", next, with_history);
    // the penalties change what the history's tokens score: the greedy pick with and without them differ for some history (a falsifier of the history's use)
    Sampling strong = pen;
    strong.greedy = true;
    strong.penalty_repeat = 50.0f;
    strong.penalty_freq = 20.0f;
    strong.penalty_present = 20.0f;
    const int top = argmax(lg);
    const std::vector<int32_t> big_history((size_t) 8, top);
    dr.sampling = &strong;
    dr.history = big_history.data();
    dr.history_len = (int) big_history.size();
    int32_t penalised_pick = -1;
    dr.next_token = &penalised_pick;
    // the same position again: place() rewinds it
    CHECK(s.decode_window(dr).ok());
    CHECK_MSG(penalised_pick != top, "a history of the greedy token with a heavy penalty still gives that token");
}

// ---- the thinking temperature: sampled until the closing tag, then the answer's (greedy) setting
void thinking(md::ModelSession& s) {
    Sampling th;
    th.greedy = true;
    th.temperature = 0.0f;
    th.think_temperature = 1.5f;
    th.top_k = 40;
    th.seed = 11;
    th.think_close_id = 999;   // never picked: the whole run is the thinking phase
    const Run t1 = drive(s, &th, 8);
    CHECK_MSG(t1.ok, "thinking phase: %s", t1.why.c_str());
    if (!t1.ok) return;
    Sampling as_sampled = th;
    as_sampled.greedy = false;
    as_sampled.temperature = 1.5f;
    as_sampled.think_temperature = -1.0f;
    const Run flat = drive(s, &as_sampled, 8);
    CHECK_MSG(flat.ok && flat.tokens == t1.tokens, "the thinking phase is not a request sampled at the thinking temperature");
    int j = 2;   // the window whose pick closes the block: the first from the third on that no earlier pick equals
    while (j < 6 && std::find(t1.tokens.begin(), t1.tokens.begin() + j, t1.tokens[(size_t) j]) != t1.tokens.begin() + j) ++j;
    CHECK(j < 6);
    th.think_close_id = t1.tokens[(size_t) j];
    const Run t2 = drive(s, &th, 8);
    CHECK_MSG(t2.ok && std::equal(t2.tokens.begin(), t2.tokens.begin() + j + 1, t1.tokens.begin()), "the windows up to the closing tag differ from the thinking run");
    bool greedy_after = t2.ok;
    for (int i = j + 1; t2.ok && i < 8; ++i) greedy_after = greedy_after && t2.tokens[(size_t) i] == argmax(t2.logits[(size_t) i]);
    CHECK_MSG(greedy_after, "after the closing tag the picks are not the answer's greedy ones");
    std::printf("thinking: sampled at 1.5 up to window %d, greedy from the closing tag\n", j);
}

// ---- the server's host forms: a logit bias, and a masked draw again over the last window
void bias_and_masks(md::ModelSession& s) {
    const Run g = drive(s, nullptr, 3);
    CHECK(g.ok);
    // ban the first greedy token through the session's bias: the next request's first token is the runner-up
    std::vector<float> bias((size_t) VOCAB, 0.0f);
    bias[(size_t) g.tokens[0]] = -INFINITY;
    CHECK(s.set_logit_bias(bias.data()).ok());
    const Run b = drive(s, nullptr, 3);
    CHECK_MSG(b.ok && b.tokens[0] != g.tokens[0], "a banned token is still the pick (%s)", b.why.c_str());
    if (b.ok) {   // the first window's logits are the model's own: the biased argmax is the largest of the others
        const int best = runner_up(b.logits[0], g.tokens[0]);
        CHECK_MSG(b.tokens[0] == best, "the biased pick is %d, the largest other logit is %d (the plain argmax %d)", b.tokens[0], best, argmax(b.logits[0]));
    }
    CHECK(s.set_logit_bias(nullptr).ok());
    const Run c = drive(s, nullptr, 3);
    CHECK_MSG(c.ok && c.tokens == g.tokens, "clearing the bias did not restore the greedy text");
    // a masked draw again over the last window (a grammar's resample): only token `allowed` is allowed, then every token but the pick is
    const Run w = drive(s, nullptr, 1);
    CHECK(w.ok);
    uint32_t only[(VOCAB + 31) / 32] = {};
    const int allowed = (w.tokens[0] + 7) % VOCAB;
    only[allowed >> 5] |= 1u << (allowed & 31);
    int32_t t = -1;
    md::Result rr = s.resample_row(0, only, nullptr, t);
    CHECK_MSG(rr.ok() && t == allowed, "a mask of one token gives %d (%s), want %d", t, rr.message.c_str(), allowed);
    uint32_t all_but[(VOCAB + 31) / 32];
    for (uint32_t& x : all_but) x = 0xFFFFFFFFu;
    all_but[w.tokens[0] >> 5] &= ~(1u << (w.tokens[0] & 31));
    rr = s.resample_row(0, all_but, nullptr, t);
    const int best = runner_up(w.logits[0], w.tokens[0]);
    CHECK_MSG(rr.ok() && t == best, "a mask banning the pick gives %d (%s), the runner-up is %d", t, rr.message.c_str(), best);
    uint32_t none[(VOCAB + 31) / 32] = {};
    rr = s.resample_row(0, none, nullptr, t);
    CHECK_MSG(!rr.ok() && rr.message.find("bans every token") != std::string::npos, "a mask of nothing: %s", rr.message.c_str());
    CHECK(!s.resample_row(1, nullptr, nullptr, t).ok());
}

// ---- the cache's end, a cancelled request and two requests in a row, as the engine's sessions have them: a named refusal and a session that goes on; no state of one request in the next
void requests_in_a_row(md::Started& started, const Run& greedy, const std::string& path) {
    md::ModelSession& s = *started.sessions.front();
    const auto clean = [&](const char* after) {
        const Run r = drive(s, nullptr, kGenerate);
        CHECK_MSG(r.ok && r.tokens == greedy.tokens, "the request after %s: %s", after, r.why.c_str());
    };
    CHECK_MSG(started.model->context() == kMaxCells, "the loaded model's context is %lld, the cache's cells are %d", (long long) started.model->context(), kMaxCells);
    // a prompt longer than the cache is refused by name, and the next request is served
    const Run big = drive(s, nullptr, 1, std::vector<int32_t>((size_t) kMaxCells + 5, 7));
    CHECK_MSG(!big.ok && big.why.find("max-context") != std::string::npos, "a prompt past the cache: %s", big.why.c_str());
    CHECK_MSG(big.status == md::Status::Refused, "a prompt past the cache ends the server");
    clean("a refused prompt");
    // a generation that reaches the cache's end: the windows up to it are served, the one past it is refused by name, and the next request is served
    const Run to_end = drive(s, nullptr, kMaxCells);
    CHECK_MSG(!to_end.ok && to_end.why.find("max-context") != std::string::npos, "generating past the cache: %s", to_end.why.c_str());
    const Run served = drive(s, nullptr, kMaxCells - (kPrompt - 1));   // positions kPrompt - 1 .. kMaxCells - 1: every one the cache holds
    CHECK_MSG(served.ok && (int) served.tokens.size() == kMaxCells - (kPrompt - 1), "up to the last cell: %s", served.why.c_str());
    clean("the cache's end");
    // a cancelled request: the server stops asking mid-text (it does not tell the session); the next request starts clean
    const Run cancelled = drive(s, nullptr, kGenerate, the_prompt(), 3);
    CHECK(cancelled.ok && cancelled.tokens.size() == 3);
    clean("a cancelled one");
    // a cancelled prefill: the prompt's read stopped between chunks, a new request begins from position 0
    md::PrefillRequest half;
    const std::vector<int32_t> head(kPromptIds, kPromptIds + 2);
    half.tokens = head.data();
    half.n_tokens = 2;
    half.pos = 0;
    CHECK(s.prefill_chunk(half).ok());
    clean("a half-read prompt");
    // two requests in a row on different prompts: the second is the text of that prompt alone (no recurrent state, cell or history of the first)
    const std::vector<int32_t> other = {99, 4, 150, 31, 8};
    const Run steps = direct(path, other, kGenerate - 1);
    const Run o1 = drive(s, nullptr, kGenerate, other);
    CHECK_MSG(steps.ok && o1.ok && o1.tokens == std::vector<int>(steps.tokens.begin() + (ptrdiff_t) other.size() - 1, steps.tokens.end()), "the second request's text is not that prompt's own (%s)", o1.why.c_str());
    clean("another prompt");
    std::printf("requests: past the cache named, the last cell served, a cancelled decode and a half-read prompt leave no trace, two prompts in a row each give their own text\n");
}

// ---- the line says what the model runs: with the device's own defaults on, the word "off" does not stand beside fused ops
void active_line_says_what_runs(const std::string& path) {
    Env e;
    open_or_skip(e);
    // the device's own defaults, not the plain forms the tests start from
    static const VulkanDevice::ProvenForm kDefaults[] = {{"fusion", 1, "the device's own default"}};
    e.dev->set_proven_forms_for_test(kDefaults, sizeof kDefaults / sizeof kDefaults[0]);
    q4::VulkanOptions o;
    o.expert_card_slots = E;   // every expert on the card: the placement the program starts with
    o.max_cells = kMaxCells;
    o.prefill_chunk = 4;       // the prompt in one layer pass of up to 4 rows
    q4::VulkanModel model;
    std::string why;
    CHECK_MSG(model.open(*e.dev, modelpack::kProfile, path, o, why), "open: %s", why.c_str());
    const bool fusion = model.options().fusion;
    const std::string line = q4::active_line(model, E);
    CHECK_MSG(line.find(fusion ? "fused ops on" : "fused ops off") != std::string::npos, "the line does not say what the model runs: %s", line.c_str());
    if (fusion) {
        CHECK_MSG(line.find("fused ops off") == std::string::npos, "the line says the fused ops are off, and the model runs them: %s", line.c_str());
        // the line the start used to build, from the options as they were asked, would say the opposite: the check could not fail
        const std::string asked = q4::active_line(o, E);
        CHECK_MSG(asked.find("fused ops off") != std::string::npos, "the options as asked and the model's own are the same: the check could not fail");
    }
    std::printf("%s\n", line.c_str());
}

// ---- the options the program starts with: model_run's speed. Every field but the three the program sets is VulkanOptions' default (what model_run runs with)
/// The prompt of the program: in batched layer passes.
static void the_program_s_prompt(const q4::VulkanOptions& o) {
    CHECK(o.prefill_chunk == q4::kProgramPrefillRows && o.prefill_chunk >= 8);   // the prompt in batched layer passes
}

/// The chunk by the kind of device: without --prefill a GPU reads in chunks that reach every kernel for many rows.
static void the_chunk_of_each_kind(const q4::VulkanOptions& def) {
    using Kind = basalt::backend::DeviceKind;
    for (const Kind gpu : {Kind::Discrete, Kind::Integrated}) {
        CHECK(q4::asked_chunk(0, gpu) == q4::kProgramPromptRows);
        CHECK(q4::asked_chunk(0, gpu) >= basalt::backend::KernelChoices{}.dense_matrix_min_rows && q4::asked_chunk(0, gpu) >= def.dense_tokens_min_rows);
    }
    for (const Kind other : {Kind::Cpu, Kind::Virtual, Kind::Unknown}) CHECK(q4::asked_chunk(0, other) == q4::kProgramPrefillRows);
}

/// The chunk that is taken: --prefill as given, below a verify window, and never above the largest.
static void the_chunk_that_is_taken() {
    using Kind = basalt::backend::DeviceKind;
    CHECK(q4::asked_chunk(4, Kind::Discrete) == q4::kProgramPrefillRows && q4::asked_chunk(512, Kind::Cpu) == 512);   // --prefill: below a verify window, as given
    CHECK(q4::asked_chunk(8192, Kind::Discrete) == q4::kMaxPrefillChunk && q4::asked_chunk(65536, Kind::Discrete) == 2048);   // and never above the largest chunk
    CHECK(q4::asked_chunk(md::kPromptChunkAuto, Kind::Discrete) == q4::kMaxPrefillChunk && q4::asked_chunk_note(md::kPromptChunkAuto).empty() && q4::asked_chunk_note(0).empty() && q4::asked_chunk_note(512).empty());
    for (const int64_t n : {(int64_t) 4, (int64_t) 8192}) {   // a number no chunk has here is named with the one taken
        const std::string note = q4::asked_chunk_note(n);
        CHECK_MSG(note.find("--prefill " + std::to_string(n)) == 0 && note.find(n < 16 ? "16 are taken" : "2048 are taken") != std::string::npos, "--prefill %lld: %s", (long long) n, note.c_str());
    }
}

/// The routing and the batching: the program runs with both on.
static void the_routing_and_the_batching(const q4::VulkanOptions& o) {
    CHECK(o.device_routing && o.batch_commands);
}

/// The held options, where this build has them.
static void the_options_that_are_held(const q4::VulkanOptions& o) {
    [&](const auto& v) {
        using O = std::decay_t<decltype(v)>;
        if constexpr (q4::kOptionsHaveFusion<O>) CHECK(!v.fusion);   // off by default until a GB10 has measured the fused forms
        if constexpr (q4::kOptionsHaveBatchHostRouted<O>) CHECK(!v.batch_host_routed);
    }(o);
}

/// The cells, the limits and the diagnostics: what the program asks for and what it leaves alone.
static void the_cells_and_the_limits(const q4::VulkanOptions& def, const q4::VulkanOptions& o) {
    CHECK(o.expert_card_slots == 256 && o.max_cells == q4::kProgramDefaultCells);   // --max-context unasked: the engine's default, 8192
    CHECK(o.layer_budget_bytes == def.layer_budget_bytes && o.ring_slots == def.ring_slots && o.ple_io == def.ple_io && o.host_workers == def.host_workers);
    CHECK(!o.serialize && !o.hc_act_e4m3 && !o.dense_act_w8a8 && !o.expert_act_f16);   // no diagnostic is on
    CHECK(o.allocation_limit_bytes == 0 && o.binding_range_bytes == 0 && o.rope_freq_base == def.rope_freq_base);
}

/// The cells of a context that is asked for: --max-context as asked, a multiple of 4: no cap of this program's.
static void the_cells_of_a_chosen_context() {
    const q4::VulkanOptions few = q4::start_options(1000, 64, 256);
    CHECK(few.expert_card_slots == 64 && few.max_cells == 1000 / 4 * 4 && few.device_routing);
    CHECK(q4::start_options(262144, 0, 256).max_cells == 262144 && q4::start_options(1000003, 0, 256).max_cells == 1000000);
}

void program_options() {
    const q4::VulkanOptions def, o = q4::start_options(0, 0, 256);
    the_program_s_prompt(o);
    the_chunk_of_each_kind(def);
    the_chunk_that_is_taken();
    the_routing_and_the_batching(o);
    the_options_that_are_held(o);
    the_cells_and_the_limits(def, o);
    the_cells_of_a_chosen_context();
}

// ---- the start line says what is active, and --kv takes the engine's names: the two this backend runs, the rest refused by name
void start_line() {
    constexpr bool kHasFusion = q4::kOptionsHaveFusion<q4::VulkanOptions>, kHasHostBatch = q4::kOptionsHaveBatchHostRouted<q4::VulkanOptions>;   // options a build may not have yet
    const q4::VulkanOptions o = q4::start_options(0, 0, 256), o8 = q4::start_options(0, 0, 256, true);
    const std::string line = q4::active_line(o, 256), host_line = q4::active_line(q4::start_options(1000, 64, 256), 256), line8 = q4::active_line(o8, 256);
    const auto says = [](const std::string& l, const char* what) { CHECK_MSG(l.find(what) != std::string::npos, "the start line does not say \"%s\": %s", what, l.c_str()); };
    for (const char* what : {"passes of 16 rows (batched)", "routing on the device", "command batching on", "256 of 256 experts", "KV fp16", "kernel forms chosen by the device"}) says(line, what);
    if (kHasFusion) says(line, "fused ops off");   // the options as they were asked; what the model runs is the device's own choice (active_line_says_what_runs)
    says(host_line, "routing on the host");
    if (kHasHostBatch) says(host_line, "one command at a time");
    says(line8, "KV int8");
    CHECK(o8.kv_int8 && !o.kv_int8 && o8.prefill_chunk == o.prefill_chunk && o8.max_cells == o.max_cells);
    bool i8 = true;
    std::string kerr;
    CHECK(q4::parse_kv("", i8, kerr) && !i8 && q4::parse_kv("fp16", i8, kerr) && !i8 && q4::parse_kv("int8", i8, kerr) && i8);
    for (const char* bad : {"nvfp4", "k8v4", "k8v5", "fp8", "int4"}) {
        kerr.clear();
        CHECK_MSG(!q4::parse_kv(bad, i8, kerr) && kerr.find(bad) != std::string::npos && kerr.find("int8") != std::string::npos, "--kv %s: %s", bad, kerr.c_str());
    }
    std::printf("%s\n", line.c_str());
}

constexpr int kStride = basalt::kernels::kLogprobStride, kTop = 5;

// a row of row_logprobs against the raw logits: the pick's log probability, the likeliest tokens, best first, ties to the lower id, and the stride's rest zeroed
bool logprobs_follow(const float* o, const std::vector<float>& l, int pick) {
    double mx = -1e300, sum = 0;
    for (float v : l) mx = std::max(mx, (double) v);
    for (float v : l) sum += std::exp((double) v - mx);
    const double lse = mx + std::log(sum);
    bool ok = std::fabs(o[1] - lse) < 1e-3 && std::fabs(o[0] - (l[(size_t) pick] - lse)) < 1e-3;
    std::vector<int> order(VOCAB);
    for (int v = 0; v < VOCAB; ++v) order[(size_t) v] = v;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return l[(size_t) a] > l[(size_t) b] || (l[(size_t) a] == l[(size_t) b] && a < b); });
    for (int k = 0; k < kTop; ++k) {
        int32_t id;
        std::memcpy(&id, &o[2 + 2 * k], sizeof id);
        ok = ok && id == order[(size_t) k] && std::fabs(o[3 + 2 * k] - (l[(size_t) order[(size_t) k]] - lse)) < 1e-3;
    }
    return ok && o[2 + 2 * kTop + 1] == 0.0f;
}

// ---- a window of rows, as a scoring request (ppl=, score=) sends it: every row's logits and pick in one pass, rows that stay, and the likeliest tokens of each
void scoring_windows(md::ModelSession& s, const std::string& path) {
    CHECK(s.max_window() == 1 && s.max_lookup_window() == 1 && s.max_verify_window() == 4);   // without --spec serving stays one token and proposes no lookup draft; scoring windows hold up to the pass's rows
    CHECK_MSG(!s.shares_prompt_prefixes() && !s.can_copy_cells_from(s, 1), "the session has no copy of another's cells, so it must not ask for checkpoints where prompts part (the interface's default is to)");
    const std::vector<int32_t> stream = {17, 201, 33, 5, 90, 12, 77, 140, 3, 61};
    const Run steps = direct(path, stream, 0);   // the model's own steps over the same tokens, for the logits of each row
    if (!steps.ok) return;
    // three windows of 4, 4 and 2 rows from position 0 (the first request after the last one: position 0 resets)
    int at = 0, picks_equal = 0, rows_total = 0;
    Apart d;
    bool lp_ok = true;
    for (int T : {4, 4, 2}) {
        std::vector<int32_t> picks((size_t) T, -1);
        md::DecodeRequest dr;
        dr.tokens = stream.data() + at;
        dr.n_tokens = T;
        dr.pos = at;
        dr.row_tokens = picks.data();
        const md::Result res = s.decode_window(dr);
        CHECK_MSG(res.ok(), "a window of %d rows at %d: %s", T, at, res.message.c_str());
        if (!res.ok()) break;
        std::vector<float> lp((size_t) T * kStride), row((size_t) VOCAB);
        const md::Result lr = s.row_logprobs(0, T, picks.data(), kTop, lp.data());
        CHECK_MSG(lr.ok(), "row_logprobs: %s", lr.message.c_str());
        for (int t = 0; t < T; ++t) {
            const std::vector<float>& want = steps.logits[(size_t) (at + t)];
            CHECK(s.copy_logits(t, row.data()).ok());
            d.add(want, row);
            picks_equal += picks[(size_t) t] == steps.tokens[(size_t) (at + t)];
            ++rows_total;
            lp_ok = lp_ok && lr.ok() && logprobs_follow(lp.data() + (size_t) t * kStride, want, picks[(size_t) t]);
        }
        CHECK(!s.copy_logits(T, row.data()).ok());   // there is no row past the window
        at += T;
    }
    CHECK_MSG(rows_total == 10 && picks_equal == rows_total, "the window picks equal the model's steps: %d of %d", picks_equal, rows_total);
    CHECK_MSG(d.relative() <= 1e-4, "the window rows' logits differ from the model's steps by %.3g", d.relative());
    CHECK_MSG(lp_ok, "a row's log probabilities or likeliest tokens differ from the raw logits'");
    // a window wider than the pass is refused, naming the limit
    const std::vector<int32_t> five(5, 3);
    md::DecodeRequest wide;
    wide.tokens = five.data();
    wide.n_tokens = 5;
    wide.pos = at;
    const md::Result wr = s.decode_window(wide);
    CHECK_MSG(!wr.ok() && wr.message.find("1 to 4") != std::string::npos, "a window of 5 rows: %s", wr.message.c_str());
    std::printf("windows: 10 rows in windows of 4, 4 and 2 give the model's own picks and logits; logprobs and the likeliest tokens follow the raw logits\n");
}

// ---- a one-token window keeps no logits when it is greedy: row_logprobs and copy_logits read them from the model
void greedy_logprobs(md::ModelSession& s) {
    const Run one = drive(s, nullptr, 2);
    CHECK(one.ok);
    std::vector<float> lp(kStride);
    const int32_t pick = one.tokens.back();
    const md::Result l = s.row_logprobs(0, 1, &pick, 3, lp.data());
    CHECK_MSG(l.ok(), "logprobs of a greedy window: %s", l.message.c_str());
    int32_t top;
    std::memcpy(&top, &lp[2], sizeof top);
    CHECK_MSG(l.ok() && top == pick && std::fabs(lp[0] - lp[3]) < 1e-6, "the greedy pick is the likeliest, its log probability the top's");
}

// ---- what the session does not do, named
void refusals(md::ModelSession& s) {
    const auto refused = [&](const Sampling& sp, const char* word, const char* what) {
        const Run r = drive(s, &sp, 1);
        CHECK_MSG(!r.ok && r.why.find(word) != std::string::npos, "%s: %s", what, r.why.c_str());
    };
    std::vector<float> bias((size_t) VOCAB, 0.0f);
    Sampling x = sampled();
    x.logit_bias = bias.data();
    refused(x, "logit-bias array", "a request's own bias array");
    uint32_t mask[(VOCAB + 31) / 32] = {};
    x = sampled();
    x.allow_mask = mask;
    refused(x, "token-mask array", "a request's own mask array");
    // the narrow list's own stages need the narrow list, as the engine's wide path has them not
    x = sampled();
    x.top_k = 0;
    x.typical_p = 0.5f;
    refused(x, "narrow", "typical with the whole row");
    // images
    md::PrefillRequest pr;
    const int32_t tok[1] = {3};
    pr.tokens = tok;
    pr.n_tokens = 1;
    pr.pos = 0;
    md::PrefillImageSpan span;
    pr.images = &span;
    pr.n_images = 1;
    const md::Result im = s.prefill_chunk(pr);
    CHECK_MSG(!im.ok() && im.message.find("images") != std::string::npos, "images: %s", im.message.c_str());
    CHECK_MSG(im.status == md::Status::Refused, "a request with images ends the server");
    // the cache: a position past kMaxCells
    md::PrefillRequest big;
    const std::vector<int32_t> many((size_t) kMaxCells + 1, 3);
    big.tokens = many.data();
    big.n_tokens = (int) many.size();
    big.pos = 0;
    const md::Result cap = s.prefill_chunk(big);
    CHECK_MSG(!cap.ok() && cap.message.find("max-context") != std::string::npos, "past the cache: %s", cap.message.c_str());
    // a position before the text, and drafts with no place to go: an error, not a throw
    pr.images = nullptr;
    pr.n_images = 0;
    pr.pos = -1;
    const md::Result before = s.prefill_chunk(pr);
    CHECK_MSG(before.status == md::Status::Error && before.message.find("position -1") != std::string::npos, "position -1: %s", before.message.c_str());
    int n = 7;
    CHECK(s.draft_end(nullptr, nullptr, -1, n, {}).status == md::Status::Error && n == 0);
    CHECK(s.draft_end(nullptr, nullptr, 4, n, {}).status == md::Status::Error);
}

}  // namespace

int main() {
    // the pack, as model_vulkan_test writes it
    synth::TempDir dir;
    const std::string path = write_small_model(dir.path);

    md::Started started;
    if (!start(path, started)) return finish("op_session_test");
    md::ModelSession& s = *started.sessions.front();
    const Run greedy = drive(s, nullptr, kGenerate);
    CHECK_MSG(greedy.ok, "greedy: %s", greedy.why.c_str());
    if (!greedy.ok) return finish("op_session_test");
    greedy_text(s, greedy, path);
    positions(s, greedy);
    sampled_text(s, greedy);
    server_asks(s);
    sampling_options(s);
    penalties(s);
    thinking(s);
    bias_and_masks(s);
    requests_in_a_row(started, greedy, path);
    program_options();
    start_line();
    active_line_says_what_runs(path);
    scoring_windows(s, path);
    greedy_logprobs(s);
    refusals(s);
    return finish("op_session_test");
}
