// tests/offload/op_sessions_test.cpp - several requests at once on a backend: sessions of their own over the sequences of one model (OpModel::beside, OpModelRequest::sessions), whose calls take
// turns. Each request must be, bit for bit, what it is alone: every token, the logits of every row it keeps, read after the others ran, and the state its last token leaves.
//   * greedy and sampled requests, prompts in parts, windows of right and wrong drafts, in turns and in no order at all;
//   * a request that ends in the middle and another that takes its session, one that is refused, one whose model call fails: the others never notice;
//   * a request cancelled inside a long pass of its prompt;
//   * the pack's drafter follows the first sequence, whoever ran last;
//   * more sessions than the model has sequences are refused, and more than the program runs; the sequences outlive the model they came from; the memory plan counts them;
//   * a prompt beside running requests is read in parts of about a second, by a clock of the test's.
// The server with several slots, over its protocol: serve_loop_vulkan_test slots.
#include "op_session_shared.hpp"
#include "taught_dflash2.hpp"
#include "watched_model.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/op_session.hpp"
#include "basalt/model/op_start.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
namespace md = basalt::model;
using namespace tiny;

namespace basalt::models::qwen4a3b { void register_vulkan_op_model(); }   // the program's own start (models/builtin.cpp)

namespace {

constexpr int kNew = 20, kCells = 128, kRows = 8;

int g_rows = kRows, g_cells = kCells;   // of a prompt's pass, and of a sequence
q4::VulkanOptions options(int sequences) {
    q4::VulkanOptions o;
    o.expert_card_slots = E;
    o.max_cells = g_cells;
    o.prefill_chunk = g_rows;
    o.rewind_windows = 1;
    o.sequences = sequences;
    return o;
}

double g_ms = 0, g_row_ms = 0;   // a clock that only the rows of a window move
int g_fail_in = 0;   // the model call of the second sequence that does its work and then reports a failure, counted down

// a sequence whose calls can fail
struct Failing final : basalt::backend::OpModel {
    std::unique_ptr<basalt::backend::OpModel> m;
    bool second = false;
    bool fails(std::string& e) { return second && g_fail_in > 0 && --g_fail_in == 0 ? (e = "an injected failure", true) : false; }
    basalt::backend::Device& device() override { return m->device(); }
    bool step(int t, std::vector<float>* l, int& g, std::string& e) override { return m->step(t, l, g, e) && !fails(e); }
    bool step_batch(const int32_t* t, int n, basalt::backend::HeadRows h, std::vector<float>* l, std::vector<int>* g, std::string& e) override {
        g_ms += n * g_row_ms;
        return m->step_batch(t, n, h, l, g, e) && !fails(e);
    }
    bool last_logits(std::vector<float>& o, std::string& e) override { return m->last_logits(o, e); }
    bool keeps_row_logits() const override { return m->keeps_row_logits(); }
    bool row_logits(int r, std::vector<float>& o, std::string& e) override { return m->row_logits(r, o, e); }
    void set_stop(std::function<bool()> stop) override { m->set_stop(std::move(stop)); }
    bool stopped() const override { return m->stopped(); }
    int window_rows() const override { return m->window_rows(); }
    int max_rows() const override { return m->max_rows(); }
    int draft_rows() const override { return m->draft_rows(); }
    bool reset(std::string& e) override { return m->reset(e); }
    bool rewind_to(int p, std::string& e) override { return m->rewind_to(p, e); }
    void arm_rewind(bool on) override { m->arm_rewind(on); }
    basalt::backend::OpDrafter* drafter() override { return m->drafter(); }
    uint64_t running_bytes() const override { return m->running_bytes(); }
    bool save_running(uint8_t* d, uint64_t n, std::string& e) override { return m->save_running(d, n, e); }
    bool restore_running(int p, const uint8_t* s, uint64_t n, std::string& e) override { return m->restore_running(p, s, n, e); }
    int position() const override { return m->position(); }
    int capacity() const override { return m->capacity(); }
    int vocab() const override { return m->vocab(); }
    std::string startup() const override { return m->startup(); }
    std::unique_ptr<basalt::backend::OpModel> beside(std::string& e) override {
        auto f = std::make_unique<Failing>();
        f->second = !given_;
        given_ = true;
        f->m = m->beside(e);
        return f->m ? std::move(f) : nullptr;
    }

private:
    bool given_ = false;
};

int g_sequences = 0;   // of the model a start makes; 0: as many as sessions are asked for
bool g_drafts = false;
std::string g_path;
std::unique_ptr<basalt::backend::OpModel> make(basalt::backend::Device& device, md::OpModelRequest& req, std::string& err) {
    q4::VulkanOptions o = options(g_sequences > 0 ? g_sequences : req.sessions);
    if (g_drafts) {
        basalt::offload::Pack pack;
        if (!basalt::offload::read_pack(req.path, modelpack::kProfile, pack, err)) return nullptr;
        q4::draft_with(o, q4::read_pack_drafter(pack).weights);
    }
    auto m = std::make_unique<q4::VulkanModel>();
    if (!m->open(device, modelpack::kProfile, req.path, o, err)) return nullptr;
    auto f = std::make_unique<Failing>();
    f->m = std::move(m);
    return f;
}

md::Result start(int sessions, md::Started& out) {
    Env e;
    open_or_skip(e);
    md::ModelDesc desc;
    desc.arch = "tiny";
    desc.n_vocab = VOCAB;
    md::OpModelRequest req;
    req.path = g_path;
    req.sessions = sessions;
    req.window_rows = kRows;
    req.reproducible = true;
    return md::start_op_model(desc, "tiny", "vulkan", req, std::unique_ptr<basalt::backend::Backend>(std::move(e.backend)), std::unique_ptr<basalt::backend::Device>(std::move(e.dev)), out);
}

struct Reply {
    Ids tokens;
    std::vector<std::vector<float>> scores;   // of each token's row
    std::vector<uint8_t> state;
    bool operator==(const Reply& o) const { return tokens == o.tokens && state == o.state && scores == o.scores; }   // (the scores are compared as floats: no NaN is among them, or it is no reply)
};

// one request over one session, a call at a time: act() runs the model, look() reads what the call left, at any later time before the session's next one
struct Request {
    Ids prompt;
    Sampling sampling;
    int parts = 5;          // the prompt's rows a call
    Ids known;              // the text it will give, to draft from; empty: no drafts
    uint32_t seed = 0;      // of the drafts' lengths and faults
    md::ModelSession* s = nullptr;
    Reply reply;
    int64_t pos = 0;
    Ids window, rows;
    bool looked = true, over = false;
    std::string why;
    std::mt19937 rng{};

    void begin(md::ModelSession& session) {
        s = &session;
        reply = {};
        pos = 0;
        over = false;
        looked = true;
        why.clear();
        rng.seed(seed);
        (void) s->set_logit_bias(nullptr);
    }
    bool good(const md::Result& r) {
        if (!r.ok()) why = r.message, over = true;
        return r.ok();
    }
    void act() {
        const int last = (int) prompt.size() - 1;
        if (pos < last) {
            md::PrefillRequest p;
            p.tokens = prompt.data() + pos;
            p.n_tokens = std::min(parts, last - (int) pos);
            p.pos = pos;
            if (good(s->prefill_chunk(p))) pos += p.n_tokens;
            return;
        }
        const size_t at = reply.tokens.size();
        window.assign(1, at == 0 ? prompt.back() : reply.tokens.back());
        if (!known.empty()) {   // up to seven drafts, right to a point and wrong after it
            const int n = std::min((int) (rng() % kRows), kNew - 1 - (int) at), right = n > 0 ? (int) (rng() % (uint32_t) (n + 1)) : 0;
            for (int i = 0; i < n; ++i) window.push_back(i < right ? known[at + (size_t) i] : (known[at + (size_t) i] + 1) % VOCAB);
        }
        rows.assign(window.size(), -1);
        md::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = (int) window.size();
        d.pos = pos;
        (window.size() > 1 ? d.row_tokens : d.next_token) = rows.data();
        Sampling w = sampling;
        w.counter = at;
        d.sampling = &w;
        looked = !good(s->decode_window(d));
    }
    void look() {
        if (looked) return;
        looked = true;
        size_t kept = 0;
        while (kept + 1 < window.size() && window[kept + 1] == rows[kept]) ++kept;
        for (size_t i = 0; i <= kept; ++i) {
            std::vector<float> l((size_t) VOCAB, NAN);
            if (!good(s->copy_logits((int) i, l.data()))) return;
            reply.scores.push_back(l);
            reply.tokens.push_back(rows[i]);
        }
        pos += (int64_t) kept + 1;
        over = (int) reply.tokens.size() >= kNew;
    }
    // the state after the last token kept; the session is placed there first, as its next window would
    void finish() {
        if (!why.empty()) return;
        md::PrefillRequest none;
        none.pos = pos;
        basalt::core::RunningState rs;
        if (good(s->prefill_chunk(none)) && good(s->running_state(pos, true, rs))) reply.state = rs.head;
    }
};

Reply alone(Request r) {
    md::Started one;
    CHECK_MSG(start(1, one).ok(), "a start of one session");
    r.begin(*one.sessions[0]);
    while (!r.over) r.act(), r.look();
    r.finish();
    CHECK_MSG(r.why.empty() && (int) r.reply.tokens.size() == kNew, "alone: %s", r.why.c_str());
    return r.reply;
}

size_t g_same = 0;
void same(const Request& r, const Reply& want, const char* what, size_t k) {
    const bool ok = r.why.empty() && r.reply == want;
    CHECK_MSG(ok, "%s, request %zu: %s, %s scores, the state is %s %s", what, k, r.reply.tokens == want.tokens ? "the same text" : "ANOTHER TEXT", r.reply.scores == want.scores ? "the same" : "OTHER",
              r.reply.state == want.state ? "the same" : "ANOTHER", r.why.c_str());
    g_same += ok;
}

struct Case { Request request; Reply want; };

std::vector<Case> cases() {
    std::vector<Case> all;
    for (int k = 0; k < 6; ++k) {
        Request r;
        r.prompt = some(9 + 7 * k, 40 + (uint32_t) k);
        r.sampling.greedy = k % 3 != 2;
        r.sampling.temperature = 1.2f;
        r.sampling.top_k = 40;
        r.sampling.seed = 7 + (uint32_t) k;
        r.parts = 3 + 2 * k;
        r.seed = 90 + (uint32_t) k;
        const Reply plain = alone(r);
        if (k % 2 == 1) r.known = plain.tokens;   // the same request with drafts: another way to the same reply
        all.push_back({r, plain});
    }
    return all;
}

// every request to its end. `order`: 0 in turns, all calls first and what they left after them; else any session at any time
void together(std::vector<Request*> live, uint32_t order) {
    std::mt19937 rng(order);
    const auto open = [&] { return std::any_of(live.begin(), live.end(), [](const Request* r) { return !r->over; }); };
    while (open()) {
        if (order == 0) {
            for (Request* r : live) if (!r->over) r->act();
            for (Request* r : live) r->look();
            continue;
        }
        Request& r = *live[rng() % live.size()];
        if (!r.looked) r.look();
        else if (!r.over) r.act();
    }
    for (Request* r : live) r->finish();
}

void in_turns_and_in_no_order(const std::vector<Case>& all) {
    for (const int n : {2, 4}) {
        md::Started many;
        CHECK_MSG(start(n, many).ok() && (int) many.sessions.size() == n, "a start of %d sessions", n);
        for (const uint32_t order : {0u, 11u, 12u}) {
            for (size_t first = 0; first + (size_t) n <= all.size(); first += 2) {   // the same sessions again and again: each request starts over in one another has used
                std::vector<Request> live;
                for (int i = 0; i < n; ++i) live.push_back(all[first + (size_t) i].request);
                std::vector<Request*> p;
                for (int i = 0; i < n; ++i) live[(size_t) i].begin(*many.sessions[(size_t) ((i + (int) first) % n)]), p.push_back(&live[(size_t) i]);
                together(p, order);
                for (int i = 0; i < n; ++i) same(live[(size_t) i], all[first + (size_t) i].want, order == 0 ? "in turns" : "in no order", first + (size_t) i);
            }
        }
    }
}

// one ends early and a new request takes its session, one is refused, one whose call fails is read again: beside a request that goes on through all of it
void comings_and_goings(const std::vector<Case>& all) {
    md::Started three;
    CHECK(start(3, three).ok());
    Request steady = all[5].request, leaves = all[1].request, joins = all[3].request, breaks = all[2].request;
    steady.begin(*three.sessions[0]);
    breaks.begin(*three.sessions[1]);   // the second sequence, whose calls can fail
    leaves.begin(*three.sessions[2]);
    for (int i = 0; i < 5; ++i)
        for (Request* r : {&steady, &leaves, &breaks}) r->act(), r->look();
    // the third session's client goes away; the session is asked for more than its cache holds, refuses, and serves the next request
    Ids far = some(kCells + 1, 3);
    md::PrefillRequest p;
    p.tokens = far.data();
    p.n_tokens = kCells + 1;
    const md::Result no = three.sessions[2]->prefill_chunk(p);
    CHECK_MSG(no.status == md::Status::Refused && has(no.message, "--max-context"), "a prompt past the cache: %s", no.message.c_str());
    joins.begin(*three.sessions[2]);
    g_fail_in = 2;
    bool failed = false;
    while (!(steady.over && joins.over && breaks.over))
        for (Request* r : {&steady, &joins, &breaks}) {
            if (r->over) continue;
            r->act();
            r->look();
            if (r == &breaks && !r->why.empty()) {
                CHECK_MSG(!failed && has(r->why, "injected"), "%s", r->why.c_str());
                failed = true;
                r->begin(*three.sessions[1]);   // the same request again, in the session that failed
            }
        }
    CHECK_MSG(failed, "the injected failure did not come");
    for (Request* r : {&steady, &joins, &breaks}) r->finish();
    same(steady, all[5].want, "through all of it", 5);
    same(joins, all[3].want, "in a session another left", 3);
    same(breaks, all[2].want, "again after a failed call", 2);
}

// the pack's drafter: the first session's reply with its drafts is its reply without, while the second session's passes come between the drafter's reading and its drafts
void drafts_beside(const std::filesystem::path& dir, const std::vector<Case>& all) {
    const std::string before = g_path;
    Request a = all[0].request, b = all[4].request;
    g_path = write_small_model(dir, "raised.basalt", raise_embeddings);
    const Reply want_a = alone(a), want_b = alone(b);
    const Taught t(a.prompt + want_a.tokens, kNew, N, VOCAB);
    g_path = write_small_model(dir, "raised.basalt", raise_embeddings, in_the_pack(t.pack, t.listed));
    g_drafts = true;
    md::Started two;
    CHECK(start(2, two).ok());
    g_drafts = false;
    CHECK_MSG(two.sessions[0]->max_window() == kRows && !two.sessions[1]->draft_begin(1, 0, 3).ok(), "the drafter is the first session's alone");
    a.begin(*two.sessions[0]);
    b.begin(*two.sessions[1]);
    long asked = 0, answered = 0, right = 0, drafted = 0;
    Ids next;
    while (!a.over || !b.over) {
        if (!a.over) {
            if (a.pos < (int64_t) a.prompt.size() - 1) a.act();
            else {
                // the window is the anchor and the drafter's drafts, as they came
                const size_t at = a.reply.tokens.size(), n = std::min(next.size(), (size_t) kNew - 1 - at);
                a.window.assign(1, at == 0 ? a.prompt.back() : a.reply.tokens.back());
                a.window.insert(a.window.end(), next.begin(), next.begin() + (std::ptrdiff_t) n);
                a.rows.assign(a.window.size(), -1);
                md::DecodeRequest d;
                d.tokens = a.window.data();
                d.n_tokens = (int) a.window.size();
                d.pos = a.pos;
                (n > 0 ? d.row_tokens : d.next_token) = a.rows.data();
                Sampling w = a.sampling;
                w.counter = at;
                d.sampling = &w;
                a.looked = !a.good(two.sessions[0]->decode_window(d));
            }
        }
        if (!b.over) b.act();
        const size_t had = a.reply.tokens.size();
        const bool window = !a.looked;
        a.look();
        b.look();
        if (window && !a.over) {
            right += (long) (a.reply.tokens.size() - had) - 1;
            next.assign((size_t) kRows - 1, -1);
            std::vector<float> chance(next.size());
            int n = 0;
            ++asked;
            const bool ok = two.sessions[0]->draft_begin(a.reply.tokens.back(), a.pos, kRows - 1).ok();
            if (!b.over && ok) b.act(), b.look();   // the other runs between the drafter's two halves as well
            if (ok && two.sessions[0]->draft_end(next.data(), chance.data(), kRows - 1, n, {}).ok()) ++answered;
            next.resize((size_t) std::max(n, 0));
            drafted += n;
        }
    }
    a.finish();
    b.finish();
    same(a, want_a, "with the pack's drafter", 0);
    same(b, want_b, "beside one that drafts", 4);
    std::printf("the drafter answered %ld of %ld times beside another request, %ld drafts right of %ld\n", answered, asked, right, drafted);
    CHECK_MSG(answered == asked && right > 0, "%ld of %ld answered, %ld right", answered, asked, right);
    g_path = before;
}

void the_number() {
    md::Started out;
    g_sequences = 2;
    const md::Result r = start(3, out);
    g_sequences = 0;
    CHECK_MSG(r.status == md::Status::Refused && has(r.message, "3 requests") && has(r.message, "--max-running") && has(r.message, "2 sequences") && out.sessions.empty(), "three sessions of two sequences: %s",
              r.message.c_str());
    CHECK(start(1, out).ok() && out.sessions.size() == 1 && !out.sessions[0]->shares_prompt_prefixes() && out.sessions[0]->prefill_window_rows() == 0);
    CHECK(start(2, out).ok() && out.sessions.size() == 2 && out.sessions[1]->shares_prompt_prefixes() && out.sessions[1]->prefill_window_rows() > 0);
    CHECK_MSG(out.sessions[1]->prefill_beside_rows() > out.sessions[1]->prefill_window_rows(), "a part of a prompt must never be read on a second thread");
}

// the sequences share what the first loaded, and keep it when the first goes
void the_first_goes() {
    Env e;
    open_or_skip(e);
    std::string err;
    auto first = std::make_unique<q4::VulkanModel>();
    CHECK_MSG(first->open(*e.dev, modelpack::kProfile, g_path, options(2), err), "%s", err.c_str());
    std::unique_ptr<basalt::backend::OpModel> second = first->beside(err);
    CHECK(second != nullptr && first->beside(err) == nullptr && has(err, "2 sequences"));
    int a = -1, b = -1;
    std::vector<float> la, lb;
    CHECK(first->step(5, &la, a, err) && second->step(5, &lb, b, err) && a == b && la == lb && first->position() == 1 && second->position() == 1);
    // one starts over, the other stays where it is
    CHECK_MSG(second->reset(err) && second->position() == 0 && first->position() == 1, "a reset: at %d and %d (%s)", second->position(), first->position(), err.c_str());
    CHECK(second->step(5, &lb, b, err) && la == lb);
    CHECK_MSG(first->step(9, &la, a, err) && second->step(9, &lb, b, err) && a == b && la == lb, "a sequence after another's reset is not what it was");
    CHECK(second->reset(err) && second->step(5, nullptr, b, err));
    first.reset();
    CHECK_MSG(second->step(9, &lb, b, err) && la == lb && second->position() == 2, "a sequence whose first is gone: %s", err.c_str());
    q4::VulkanModel closed, other;
    CHECK(!other.open_beside(closed, err) && has(err, "not open"));
}

// a request cancelled inside a long pass of its prompt, before the pass's second layer: the one beside it goes on as if nothing had been, and the same prompt again gives its reply
void a_stop_inside_a_pass(const std::vector<Case>& all) {
    g_rows = 128, g_cells = 256;
    static_assert(128 > q4::kUnstoppedRows);
    Request steady = all[5].request, stops = all[0].request;
    stops.prompt = some(180, 77);
    stops.parts = g_rows;
    const Reply want_steady = alone(steady), want_stops = alone(stops);
    md::Started two;
    CHECK(start(2, two).ok());
    steady.begin(*two.sessions[0]);
    stops.begin(*two.sessions[1]);
    for (int i = 0; i < 6; ++i) steady.act(), steady.look();
    int asked = 0;
    md::PrefillRequest p;
    p.tokens = stops.prompt.data();
    p.n_tokens = g_rows;
    p.stop = [&] { return ++asked == 3; };   // the session asks before the pass, the model before each layer
    auto& stopped = static_cast<md::OpSession&>(*two.sessions[1]);
    const md::Result r = stopped.prefill_chunk(p);
    basalt::core::RunningState rs;
    CHECK_MSG(r.ok() && asked == 3 && !stopped.running_state(stopped.positions(), true, rs).ok(), "stopped inside a pass: asked %d times, %s", asked, r.message.c_str());
    together({&steady, &stops}, 0);
    same(steady, want_steady, "beside one stopped inside a pass", 5);
    same(stops, want_stops, "stopped inside a pass and asked again", 0);
    g_rows = kRows, g_cells = kCells;
}

// the memory plan: a sequence more is MemoryReport::sequence more
void the_plan() {
    std::string err;
    basalt::offload::Pack pack;
    q4::MemoryReport one, three;
    CHECK(basalt::offload::read_pack(g_path, modelpack::kProfile, pack, err) && q4::plan_memory(pack, options(1), one, err) && q4::plan_memory(pack, options(3), three, err));
    CHECK_MSG(three.device_total() == one.device_total() + 2 * one.sequence && three.kv == 3 * one.kv && one.sequence > one.kv && one.sequences == 1 && three.sequences == 3,
              "one %llu, three %llu, a sequence %llu", (unsigned long long) one.device_total(), (unsigned long long) three.device_total(), (unsigned long long) one.sequence);

    // and what the device really gave out for two sequences more, after windows of growing size with every row's logits in each: to the byte, for two sizes of the context
    const auto taken = [&](int sequences) {
        Env e;
        open_or_skip(e);
        const uint64_t before = e.dev->memory_buffer_bytes();
        q4::VulkanModel first;
        CHECK_MSG(first.open(*e.dev, modelpack::kProfile, g_path, options(sequences), err), "%s", err.c_str());
        std::vector<std::unique_ptr<basalt::backend::OpModel>> more;
        for (int i = 1; i < sequences; ++i) more.push_back(first.beside(err));
        const Ids t = some(kRows, 6);
        for (int i = 0; i < sequences; ++i) {
            basalt::backend::OpModel& m = i == 0 ? static_cast<basalt::backend::OpModel&>(first) : *more[(size_t) i - 1];
            for (const int rows : {2, 5, kRows}) CHECK_MSG(m.step_batch(t.data(), rows, basalt::backend::HeadRows::All, nullptr, nullptr, err), "%d rows: %s", rows, err.c_str());
        }
        return e.dev->memory_buffer_bytes() - before;
    };
    for (const int cells : {4 * kCells, kCells}) {
        g_cells = cells;
        CHECK(q4::plan_memory(pack, options(1), one, err));
        const uint64_t more = taken(3) - taken(1), planned = 2 * one.sequence;
        std::printf("two sequences more of %d positions: %llu bytes planned, %llu taken of the device\n", cells, (unsigned long long) planned, (unsigned long long) more);
        CHECK_MSG(more == planned, "%d positions: planned %llu, taken %llu", cells, (unsigned long long) planned, (unsigned long long) more);
    }
}

// a part of a prompt takes about a second at the speed of the part before, whatever the device
void the_parts() {
    md::Started two;
    CHECK(start(2, two).ok());
    auto& s = static_cast<md::OpSession&>(*two.sessions[1]);
    s.set_timed_drafts(true, [] { return g_ms; });
    CHECK_MSG(s.prefill_window_rows() == md::OpSession::kPartFirst, "%d rows before any part was timed", s.prefill_window_rows());
    const Ids t = some(33, 8);
    md::PrefillRequest p;
    p.tokens = t.data();
    p.n_tokens = 32;
    for (const auto& [row_ms, rows] : {std::pair{5.0, 192}, std::pair{15.5, 64}, std::pair{400.0, 16}, std::pair{0.001, 4096}}) {
        g_row_ms = row_ms;
        CHECK(s.prefill_chunk(p).ok());
        CHECK_MSG(s.prefill_window_rows() == rows, "at %g ms a row a part has %d rows, not %d", row_ms, s.prefill_window_rows(), rows);
    }
    g_row_ms = 0;
    p.n_tokens = 3;   // too few to say anything of the speed
    CHECK(s.prefill_chunk(p).ok() && s.prefill_window_rows() == 4096);
}

// what the program's own start says to more requests than it runs, before it reads the pack
void the_program_s_limit() {
    Env e;
    open_or_skip(e);
    q4::register_vulkan_op_model();
    md::OpModelRequest req;
    req.path = "no-such-pack";
    std::string at, over;
    req.sessions = q4::kProgramRequests;
    CHECK(md::find_op_model("qwen4exp", "vulkan")(*e.dev, req, at) == nullptr && !has(at, "--max-running"));
    req.sessions = q4::kProgramRequests + 1;
    CHECK(md::find_op_model("qwen4exp", "vulkan")(*e.dev, req, over) == nullptr);
    CHECK_MSG(has(over, "--max-running 9") && has(over, "at most 8"), "%s", over.c_str());
    std::printf("%s\n", over.c_str());
}

}  // namespace

int main() {
    synth::TempDir dir;
    g_path = write_small_model(dir.path);
    md::register_op_model("tiny", "vulkan", make);
    const std::vector<Case> all = cases();
    in_turns_and_in_no_order(all);
    comings_and_goings(all);
    a_stop_inside_a_pass(all);
    drafts_beside(dir.path, all);
    the_number();
    the_first_goes();
    the_plan();
    the_parts();
    the_program_s_limit();
    std::printf("%zu replies beside others equal to the reply alone (text, scores, state)\n", g_same);
    return finish("op_sessions_test");
}
