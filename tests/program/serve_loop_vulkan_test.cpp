// tests/program/serve_loop_vulkan_test.cpp - the serve loop itself (src/program/serve, run_session) over the session of a Vulkan model, driven over its protocol by a client that waits
// for each reply, as the server does. The model is the small pack of model_vulkan_test, with a byte vocabulary (id = byte) in a pack of its own.
//
// Every reply is compared with the same request's on a second server that keeps nothing between requests (--prompt-cache 0): the tokens, and each token's log probability line.
//   serve_loop_vulkan_test chat fp16 | int8      what a user does in a chat: further turns, the last reply again, an earlier message edited, two conversations in turns, a cancelled reply and a
//                                                cancelled prompt, a conversation too long. Also the tokens the model really read, counted at the model.
//   serve_loop_vulkan_test requests              each kind of request the server can send: in the slot, as it sends them, and outside one, without drafts and with prompt lookup in windows of 8
//                                                rows; each is answered, the four alike, and the engine lives
//   serve_loop_vulkan_test lookup                prompt lookup in a chat whose text repeats itself, and in one whose text does not: drafts confirmed and drafts taken back, the replies the same
//   serve_loop_vulkan_test drafter               a drafter of the model's own, right and wrong and failing: the replies the same, and the engine lives
//   serve_loop_vulkan_test pack-drafter          the DFlash 2 drafter in the model's own pack: the replies the same, with drafts in every round and with the rounds chosen by the clock
//   serve_loop_vulkan_test cancel                a long prompt whose client goes away while it is read: the read ends at once, the request behind it is served, the prompt again goes on from a checkpoint
//   serve_loop_vulkan_test lost                  the device is lost, at 24 places over a chat: the request that runs fails with a reason, the log names it, the engine ends by itself
//   serve_loop_vulkan_test slots                 several requests at once, in slots of their own: each reply the one alone, while others come, end, are cancelled or refused; a long prompt
//                                                beside a running reply, and one that gives way to a short request; a start of a prompt taken from another slot
//   serve_loop_vulkan_test restart               a server started again on its cache folder: with the same --kv the conversation goes on, with the other it is refused and read in full
// The other role, which the first starts as a child process: serve_loop_vulkan_test --serve PACK TOKENIZER key=value...
#include "basalt/core/diag_names.hpp"
#include "basalt/model/op_start.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/program/options.hpp"
#include "stub_adapter.hpp"
#include "program/serve/session_engine.hpp"
#include "taught_dflash2.hpp"
#include "watched_model.hpp"

#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

using namespace vkt;
using namespace tiny;
namespace q4 = basalt::models::qwen4a3b;
namespace bk = basalt::backend;
namespace md = basalt::model;

namespace {

constexpr int kTurn = 250, kCells = 512, kPassRows = 16;   // kPassRows: a prompt's pass, unless a client asks for prompt-rows
using Ids = std::vector<int32_t>;

// ---------------------------------------------------------------------------------------------------------------- the server

std::map<std::string, std::string> g_opt;
int opt(const char* key, int otherwise) { return g_opt.count(key) != 0 ? std::atoi(g_opt[key].c_str()) : otherwise; }

Watched* g_watched = nullptr;
KnowingDrafter* g_drafter = nullptr;

Ids read_ids(const std::string& list) {
    Ids t;
    std::istringstream s(list);
    for (std::string one; std::getline(s, one, ',');) t.push_back(std::atoi(one.c_str()));
    return t;
}
std::string write_ids(const Ids& ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) s += (i != 0 ? "," : "") + std::to_string(ids[i]);
    return s;
}

// a drafter of the model's own that knows the texts of a file, a line each
void give_drafter(Watched& model, const std::string& texts) {
    auto d = std::make_unique<KnowingDrafter>(model);
    std::ifstream f(texts);
    for (std::string line; std::getline(f, line);) d->texts.push_back(read_ids(line));
    d->wrong_every = 4;
    d->fail_end_in = opt("fail-draft", 0);
    d->fail_commit_in = opt("fail-commit", 0);
    model.row_by_row = true;
    g_drafter = d.get();
    model.own = std::move(d);
}

// the submits to the device since the first token was read, and the one from which on the device is lost (0: none), as a driver reports it: the call fails, and every later one
PFN_vkQueueSubmit g_submit = nullptr;
long g_submits = 0, g_lost_from = 0;
VkResult counted_submit(VkQueue q, uint32_t n, const VkSubmitInfo* s, VkFence f) {
    if (g_watched == nullptr || g_watched->read == 0) return g_submit(q, n, s, f);
    if (++g_submits < g_lost_from || g_lost_from == 0) return g_submit(q, n, s, f);
    if (g_submits == g_lost_from) std::fprintf(stderr, "TEST: the device is lost at submit %ld\n", g_submits);
    return VK_ERROR_DEVICE_LOST;
}

std::unique_ptr<bk::OpModel> make_model(bk::Device& device, md::OpModelRequest& req, std::string& err) {
    auto c = std::make_unique<Watched>();
    q4::VulkanOptions o;
    o.expert_card_slots = E;
    o.max_cells = kCells;
    o.prefill_chunk = (int) opt("prompt-rows", kPassRows);
    o.kv_int8 = opt("int8", 0) != 0;
    o.rewind_windows = req.window_rows > 1 ? 1 : 0;
    o.sequences = req.sessions;
    basalt::offload::Pack pack;   // the pack's own drafter, as the program's start takes it
    q4::Drafting drafting;
    if (!basalt::offload::read_pack(req.path, modelpack::kProfile, pack, err) || !q4::plan_drafting(pack, req.drafter, req.window_rows, o, drafting, err)) return nullptr;
    if (!c->m.open(device, modelpack::kProfile, req.path, o, err)) return nullptr;
    g_watched = c.get();
    if (g_opt.count("texts") != 0) give_drafter(*c, g_opt["texts"]);
    VkApi& api = static_cast<VulkanDevice&>(device).api();
    g_submit = api.QueueSubmit;
    api.QueueSubmit = counted_submit;
    g_lost_from = opt("lost-from", 0);
    return c;
}

int serve(const std::string& pack, const std::string& tokenizer) {
    Env e;
    open_or_skip(e);   // 77 where there is no device
    md::register_op_model("tiny", "vulkan", make_model);
    md::ModelDesc desc;
    desc.arch = "tiny";
    desc.n_vocab = VOCAB;
    desc.context_length = kCells;
    md::OpModelRequest req;
    req.path = pack;
    req.window_rows = opt("spec", 1);
    req.sessions = std::max(1, opt("batch", 1));
    req.prompt_checkpoint_rows = opt("prompt-cache-every", 0);
    req.reproducible = opt("timed", 0) == 0;
    md::Started started;
    const md::Result r = md::start_op_model(desc, "tiny", "vulkan", req, std::unique_ptr<bk::Backend>(std::move(e.backend)), std::unique_ptr<bk::Device>(std::move(e.dev)), started);
    if (!r.ok()) { std::fprintf(stderr, "start: %s\n", r.message.c_str()); return 3; }
    basalt::program::CommonOptions o;
    o.model = pack;
    o.arch = "tiny";
    o.serve = true;
    o.max_context = kCells;
    o.batch = opt("batch", 1);
    o.turn_token = kTurn;
    o.prompt_cache = opt("prompt-cache", o.prompt_cache);
    o.prompt_cache_root = 16;   // the default asks a system prompt of 2048 tokens
    o.conversation_cache_mib = opt("conversation-cache-mib", 0);
    o.conversation_cache_min_free_mib = 64;
    o.ram_reserve_mib = 0;
    o.grammar = o.more_samplers = true;
    o.spec = opt("spec", 0);
    o.suffix_draft = o.spec >= 2 ? opt("suffix-draft", 3) : 0;   // its default
    o.reproducible = req.reproducible;      // unless timed=1 the draft policy has no clock: the same windows on every machine
    if (g_opt.count("disk") != 0) {
        o.conversation_cache_dir = g_opt["disk"];
        o.conversation_cache_disk_mib = 64;
        o.conversation_cache_disk_min_tokens = 1;
    }
    if (g_opt.count("draft-log") != 0) basalt::core::diagnostic_names().draft_log = g_opt["draft-log"];
    o.ppl_out = tokenizer + ".ppl";
    basalt::core::ModelFile file;
    std::string err;
    if (!file.open(tokenizer, err, true) || !file.load_meta(err)) { std::fprintf(stderr, "the tokenizer's pack: %s\n", err.c_str()); return 4; }
    const stub::StubAdapter adapter("tiny", "tiny");
    const int rc = basalt::program::serve::run_session(o, file, adapter, started);
    if (g_drafter != nullptr)
        std::fprintf(stderr, "DRAFTER begins=%ld lost=%ld failures=%ld broken=%s.\n", g_drafter->begins, g_drafter->lost, g_drafter->failures, g_drafter->broken.c_str());
    std::fprintf(stderr, "SUBMITS %ld\n", g_submits);
    std::printf("\nREAD %ld\n", g_watched->read);
    std::fflush(stdout);
    return rc;
}

// a vocabulary of the 256 bytes, with one merge
std::string write_tokenizer(const fs::path& dir) {
    std::string vocab = "{", types = "[";
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const int cp = direct ? b : extra++;
        std::string key;
        if (cp < 0x80) key += (char) cp;
        else { key += (char) (0xC0 | (cp >> 6)); key += (char) (0x80 | (cp & 63)); }
        if (b == 1) key = "ab";
        if (key == "\"" || key == "\\") key = "\\" + key;
        vocab += (b != 0 ? ",\"" : "\"") + key + "\":" + std::to_string(b);
        types += b != 0 ? ",1" : "1";
    }
    return synth::write_pack(dir / "tokenizer.basalt", {{"meta", "{}"}, {"tokenizer/vocab.json", vocab + "}"}, {"tokenizer/token_type.json", types + "]"}, {"tokenizer/merges.txt", "a b\n"},
                                                       {"tokenizer/tokenizer.json", "{\"pre\": \"tiny\"}"}});
}

// ---------------------------------------------------------------------------------------------------------------- the client

struct Files { std::string self, pack, tokenizer, dir; } g_files;

struct Reply {
    Ids tokens;
    std::vector<std::string> logprobs;
    int reused = -1;
    std::string end;   // the reply's last line
    bool ok() const { return end.rfind("ERR", 0) != 0 && !end.empty(); }
};

class Client {
public:
    explicit Client(std::string name, std::vector<std::string> options = {}) : name_(std::move(name)) {
        std::vector<std::string> argv{g_files.self, "--serve", g_files.pack, g_files.tokenizer};
        slot_ = true;
        for (const std::string& o : options) {
            if (o == "batch=0") slot_ = false;
            argv.push_back(o);
        }
        std::string err;
        CHECK_MSG(basalt::platform::spawn_piped(argv, g_files.dir + "/" + name_ + ".log", child_, err), "%s does not start: %s", name_.c_str(), err.c_str());
        until({"READY"});
    }
    ~Client() { if (child_.in_fd >= 0) (void) quit(); }

    void send(const std::string& text) { CHECK_MSG(basalt::platform::pipe_write_all(child_.in_fd, text.data(), text.size()), "%s: the engine is gone", name_.c_str()); }
    // the lines up to the first that starts with one of `ends`
    std::vector<std::string> until(const std::vector<std::string>& ends) {
        std::vector<std::string> got;
        if (!read_until(ends, got)) died();
        return got;
    }
    // the same, for an engine that may end: false when its output closes first
    bool read_until(const std::vector<std::string>& ends, std::vector<std::string>& got) {
        for (;;) {
            size_t at;
            while ((at = buffer_.find('\n')) == std::string::npos) {
                char piece[4096];
                const int64_t n = basalt::platform::pipe_read(child_.out_fd, piece, sizeof piece);
                if (n <= 0) return false;
                buffer_.append(piece, (size_t) n);
            }
            got.push_back(buffer_.substr(0, at));
            buffer_.erase(0, at + 1);
            for (const std::string& e : ends)
                if (got.back().rfind(e, 0) == 0) return true;
        }
    }
    std::string head(int n, const std::string& keys) const { return (slot_ ? "BGEN 0 " : "GEN ") + std::to_string(n) + " " + keys + (keys.empty() ? "" : " "); }
    std::vector<std::string> ends() const { return slot_ ? std::vector<std::string>{"BDONE", "ERR"} : std::vector<std::string>{"DONE", "ERR"}; }
    Reply take(const std::vector<std::string>& lines) const {
        Reply r;
        r.end = lines.back();
        for (const std::string& l : lines) {
            std::istringstream s(l);
            std::string word;
            s >> word;
            int slot = 0;
            if (word == "BT" || word == "BP") s >> slot;
            if (word == "T" || word == "BT") for (int t; s >> t;) r.tokens.push_back(t);
            else if (word == "P" || word == "BP") { std::string rest; std::getline(s, rest); r.logprobs.push_back(rest); }
            else if (word == "REUSED") s >> r.reused;
        }
        return r;
    }
    Reply ask(const Ids& ids, int n = 8, const std::string& keys = "logprobs=5") {
        send(head(n, keys) + write_ids(ids) + "\n");
        return take(until(ends()));
    }
    // a scoring request runs outside the slot whatever the start, and ends with DONE
    Reply score(const Ids& ids, const std::string& keys) {
        send("GEN 1 " + keys + " " + write_ids(ids) + "\n");
        return take(until({"DONE", "ERR"}));
    }
    bool in_slot() const { return slot_; }
    // the code an engine ends with by itself, its input still open; -1 when it does not within 30 s
    int ends_by_itself() {
        const int code = basalt::platform::child_wait(child_.child, 30000);
        if (code == -1) basalt::platform::child_terminate(child_.child);
        basalt::platform::close_fd(child_.in_fd);
        basalt::platform::close_fd(child_.out_fd);
        basalt::platform::child_close(child_.child);
        child_.in_fd = -1;
        return code;
    }
    long quit() {   // the tokens the model read in the server's life
        send("QUIT\n");
        const std::string last = until({"READ "}).back();
        basalt::platform::close_fd(child_.in_fd);
        const int rc = basalt::platform::child_wait(child_.child, 60000);
        CHECK_MSG(rc == 0, "%s ended with %d", name_.c_str(), rc);
        basalt::platform::close_fd(child_.out_fd);
        basalt::platform::child_close(child_.child);
        child_.in_fd = -1;
        return std::atol(last.c_str() + 5);
    }
    std::string log() const {
        std::ifstream f(g_files.dir + "/" + name_ + ".log");
        return {std::istreambuf_iterator<char>(f), {}};
    }

private:
    [[noreturn]] void died() {
        const int rc = basalt::platform::child_wait(child_.child, 60000);
        if (rc == 77) { std::printf("%s\n", log().c_str()); std::exit(77); }   // no device: the child said so
        const std::string l = log();
        std::printf("FAIL %s: the engine ended with %d\n%s\n", name_.c_str(), rc, l.substr(l.size() > 1500 ? l.size() - 1500 : 0).c_str());
        std::exit(1);
    }
    std::string name_, buffer_;
    basalt::platform::PipedChild child_;
    bool slot_ = true;
};

Ids some(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    Ids t((size_t) n);
    for (int32_t& x : t) x = (int32_t) (rng() % 249);   // no turn token by chance
    return t;
}
Ids operator+(Ids a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
Ids turn(int n, uint32_t seed) { return Ids{kTurn} + some(n, seed); }
const Ids kReplyHeader{kTurn, 7};

// a request on the server under test and on the one that keeps nothing; `least`: the tokens it must not read again (-1: it must read them all)
struct Pair {
    Client& tested;
    Client& plain;
    long prompts = 0, replies = 0;
    int same = 0;
    Ids ask(const char* what, const Ids& ids, int least, const std::string& keys = "logprobs=5", int n = 8) {
        const Reply a = tested.ask(ids, n, keys), b = plain.ask(ids, n, keys);
        const bool ok = a.ok() && b.ok() && (int) a.tokens.size() == n && a.tokens == b.tokens && a.logprobs == b.logprobs && (int) a.logprobs.size() == n;
        CHECK_MSG(ok, "%s: %s (%s / %s)", what, a.tokens == b.tokens ? "the same text, other log probabilities" : "ANOTHER TEXT", a.end.c_str(), b.end.c_str());
        CHECK_MSG(b.reused == 0, "%s: the server that keeps nothing reused %d tokens", what, b.reused);
        CHECK_MSG(least < 0 ? a.reused == 0 : a.reused >= least, "%s: it reused %d of %zu tokens, expected %d", what, a.reused, ids.size(), least);
        std::printf("%-58s prompt %4zu, reused %4d\n", what, ids.size(), a.reused);
        prompts += (long) ids.size();
        replies += (long) a.tokens.size() - 1;
        same += ok;
        return a.tokens;
    }
};

void chat(const std::string& kv) {
    const std::string form = std::string("int8=") + (kv == "int8" ? "1" : "0");
    Client s("chat", {form, "conversation-cache-mib=64"}), plain("plain", {form, "prompt-cache=0"});
    Pair p{s, plain};
    const Ids &R = kReplyHeader, system = turn(40, 1), u1 = turn(60, 2), u2 = turn(25, 3), u3 = turn(30, 4);
    const auto len = [](const Ids& x) { return (int) x.size(); };
    Ids h1 = system + u1 + R;
    h1 = h1 + p.ask("the first message", h1, -1);
    Ids h2 = h1 + u2 + R;
    h2 = h2 + p.ask("the second message", h2, len(system + u1));
    const Ids third = h2 + u3 + R;
    p.ask("the third message", third, len(h1 + u2));
    p.ask("the last reply again", third, len(third) - 1);
    p.ask("the last reply again, sampled", third, len(third) - 1, "logprobs=5 temperature=1.1 top_k=40 seed=4");
    const Ids edited = h1 + turn(22, 33) + R;
    p.ask("on from an edited second message", edited + p.ask("the second message edited", edited, len(system)) + turn(12, 5) + R, len(edited) - 2);
    const Ids first = system + turn(50, 34) + R;
    p.ask("on from an edited first message", first + p.ask("the first message edited", first, len(system)) + turn(9, 6) + R, len(first) - 2);
    Ids a = Ids{11} + some(70, 7) + R, b = Ids{12} + some(55, 8) + R;   // two conversations in turns, nothing in common
    int held_a = -1, held_b = -1;
    for (uint32_t i = 0; i < 3; ++i) {
        const Ids ra = p.ask("one conversation", a, held_a);
        held_a = len(a) - 2;
        a = a + ra + turn(14, 40 + i) + R;
        const Ids rb = p.ask("another, in turns with it", b, held_b);
        held_b = len(b) - 2;
        b = b + rb + turn(17, 50 + i) + R;
    }
    // a reply cancelled after four tokens; the client goes on from all it saw, and from two tokens of it
    s.send(s.head(200, "logprobs=5") + write_ids(b) + "\n");
    std::vector<std::string> seen;
    for (int n = 0; n < 4; ++n) for (const std::string& l : s.until({"T ", "BT "})) seen.push_back(l);
    s.send("BSTOP 0\n");
    for (const std::string& l : s.until({"BDONE", "ERR"})) seen.push_back(l);
    const Reply cut = s.take(seen);
    CHECK_MSG(has(cut.end, "cancel") && cut.tokens.size() >= 4 && cut.tokens.size() < 200, "the cancelled reply: %s", cut.end.c_str());
    p.ask("a new turn after a cancelled reply", b + cut.tokens + turn(15, 60) + R, len(b) - 2);
    p.ask("a new turn, two tokens of the reply kept", b + Ids(cut.tokens.begin(), cut.tokens.begin() + 2) + turn(15, 61) + R, len(b) - 2);
    // a prompt cancelled while it is read
    s.send(s.head(5, "") + write_ids(Ids{13} + some(300, 9)) + "\n");
    s.until({"RESUME"});
    s.send("STOP\n");
    const std::string stopped = s.until({"DONE", "ERR"}).back();
    CHECK_MSG(has(stopped, "cancel"), "a prompt cancelled while it was read: %s", stopped.c_str());
    p.ask("the first conversation after it", a, held_a);
    // too long for the cache: refused by name, and the server goes on; the longest that fits is 8 positions short of it
    const Reply over = s.ask(Ids{14} + some(kCells + 40, 10));
    CHECK_MSG(has(over.end, "context_overflow"), "a conversation longer than the cache: %s", over.end.c_str());
    p.ask("the longest conversation the cache holds", Ids{14} + some(kCells - 8 - 5 - 1, 10), -1, "logprobs=5", 5);
    p.ask("the first conversation after that", a, held_a);
    const long read = s.quit(), all = plain.quit();
    std::printf("%d replies equal; the model read %ld tokens, %ld without the caches (which had neither cancelled request)\n", p.same, read, all);
    CHECK_MSG(p.same == 20, "%d replies equal, 20 were asked", p.same);
    CHECK(all == p.prompts + p.replies);
    CHECK_MSG(read * 10 < all * 6, "the caches saved less than two fifths of the reading");
}

// the kinds of request serve/ sends (serve/engine/process.py), and the reply each must have
void requests() {
    const Ids prompt = Ids{kTurn, 's', 'a', 'y', ' ', 't', 'h', 'e', ' ', 'w', 'o', 'r', 'd', ' ', 'a', 'g', 'a', 'i', 'n', kTurn, 7};
    std::map<std::string, Reply> kept[4];
    const char* const names[4] = {"in the slot", "outside it", "in the slot with prompt lookup", "outside it with prompt lookup"};
    for (int which = 0; which < 4; ++which) {
        Client s("requests" + std::to_string(which), {which % 2 == 0 ? "batch=1" : "batch=0", which < 2 ? "spec=0" : "spec=8"});
        std::map<std::string, Reply>& out = kept[which];
        const Reply base = s.ask(prompt, 8, "logprobs=5 seed=1");
        CHECK_MSG(base.ok() && base.tokens.size() == 8 && base.logprobs.size() == 8, "a greedy request: %s", base.end.c_str());
        if (!base.ok()) return;
        out["greedy"] = base;
        const auto text = [](const Reply& r) { std::string t; for (int32_t x : r.tokens) t += (char) x; return t; };
        // `like`: the text it must have (null: any)
        const auto answered = [&](const std::string& keys, const Ids* like = nullptr, int n = 8) {
            const Reply r = s.ask(prompt, n, keys);
            CHECK_MSG(r.ok() && !r.tokens.empty(), "[%s] was not answered: %s", keys.c_str(), r.end.c_str());
            CHECK_MSG(like == nullptr || r.tokens == *like, "[%s] gives another text", keys.c_str());
            return out[keys] = r;
        };
        const auto refused = [&](const Reply& r, const char* word) { CHECK_MSG(!r.ok() && has(r.end, word), "refused with \"%s\", got: %s", word, r.end.c_str()); };
        answered("", &base.tokens);   // no seed: the request the server sends most
        const Reply sampled = answered("temperature=1.2 top_k=40 seed=5");
        answered("temperature=1.2 top_k=40 seed=5 logprobs=0", &sampled.tokens);
        CHECK(sampled.tokens != base.tokens);
        CHECK(s.ask(prompt, 8, "temperature=1.2 top_k=40").ok());   // the clock's seed: any text
        for (const char* k : {"temperature=1.2 seed=5", "temperature=1.2 top_k=200 seed=5", "temperature=1.2 top_k=-1 seed=5", "temperature=1.2 top_p=0.9 min_p=0.02 seed=5",
                              "penalty_repeat=1.3 penalty_freq=0.2 penalty_present=0.2 penalty_last_n=64", "temperature=1.1 top_k=40 seed=5 tfs=0.9", "temperature=1.1 top_k=40 seed=5 typ=0.9",
                              "temperature=1.1 top_k=40 seed=5 top_a=0.1", "temperature=1.1 top_k=40 seed=5 xtc_p=0.5 xtc_t=0.05", "temperature=1.1 top_k=40 seed=5 dyna_lo=0.5 dyna_hi=1.5",
                              "temperature=1.1 top_k=40 seed=5 sm_f=0.3 sm_c=1.1", "script_filter=auto", "script_filter=ban-cjk", "script_filter=ban-latin", "think_temp=0.8 think_close=33 seed=3",
                              "think_temp=0.8 think_close=0 think_close_seq=33,34 seed=3"})
            answered(k);
        CHECK(answered("logprobs=20", &base.tokens).logprobs.size() == 8);
        refused(s.ask(prompt, 8, "adapter=none-here"), "no adapter has the name 'none-here'");   // never the base model's text under an adapter's name
        answered("relax=0.5", &base.tokens);
        // a logit bias: the token it bans is gone, and the next request has none
        const Reply banned = answered("logit_bias=" + std::to_string(base.tokens[0]) + ":-100");
        CHECK_MSG(std::find(banned.tokens.begin(), banned.tokens.end(), base.tokens[0]) == banned.tokens.end(), "the banned token is in the reply");
        answered("logprobs=1", &base.tokens);
        answered("logprobs=2 logit_bias=65:100", nullptr, 24);                          // one token over and over: a lookup draft is right
        answered("logprobs=2 penalty_repeat=1.2 penalty_last_n=8 logit_bias=65:9,66:9,67:9", nullptr, 24);   // and nearly
        // a grammar, greedy, sampled and with log probabilities
        const std::string integer = text(answered("grammar={\"kind\":\"json_schema\",\"schema\":{\"type\":\"integer\"}}", nullptr, 12));
        CHECK_MSG(!integer.empty() && integer.find_first_not_of("-0123456789") == std::string::npos, "an integer by grammar: %s", integer.c_str());
        const std::string word = text(answered("temperature=1.0 seed=2 grammar={\"kind\":\"json_schema\",\"schema\":{\"enum\":[\"yes\",\"no\"]}}", nullptr, 12));
        CHECK_MSG(word == "\"yes\"" || word == "\"no\"", "one of two words by grammar: %s", word.c_str());
        answered("logprobs=3 grammar={\"kind\":\"json_object\"}", nullptr, 12);
        refused(s.ask(prompt, 8, "grammar={\"kind\":\"nope\"}"), "grammar");
        // the reply so far as a part of the prompt
        CHECK((out["reply"] = s.ask(prompt + Ids(base.tokens.begin(), base.tokens.begin() + 3), 5, "logprobs=5 reply=" + std::to_string(prompt.size()))).tokens == Ids(base.tokens.begin() + 3, base.tokens.end()));
        CHECK((out["one token"] = s.ask({65})).ok());
        // the quality suite's scoring request: windows of several given tokens
        const Reply scored = s.score(prompt + some(40, 3), "score=4 score_top=5");
        CHECK_MSG(scored.ok(), "a scoring request: %s", scored.end.c_str());
        // what the engine itself refuses
        refused(s.ask({1, 999}), "vocabulary");
        refused(s.ask(prompt, 8, "temperature=-1"), "temperature");
        refused(s.ask(some(kCells + 1, 5)), "context_overflow");
        // text for the engine to tokenize, a prompt held by handle, and a request for it
        const std::string words = "hello there";
        s.send((s.in_slot() ? "BGENT 0 6 " : "GENT 6 ") + std::to_string(words.size()) + "\n" + words);
        out["text"] = s.take(s.until(s.ends()));
        CHECK_MSG(out["text"].ok() && out["text"].tokens.size() == 6, "a text request: %s", out["text"].end.c_str());
        s.send("PROMPT " + std::to_string(words.size()) + "\n" + words);
        std::istringstream held(s.until({"PROMPT"}).back());
        std::string word0, handle;
        held >> word0 >> handle;
        s.send(s.head(6, "") + "#" + handle + "\n");
        const Reply by_handle = s.take(s.until(s.ends()));
        CHECK_MSG(by_handle.tokens == out["text"].tokens, "a request by handle: %s", by_handle.end.c_str());
        // commands between requests: answered, whatever the answer, and the engine goes on
        for (const char* c : {"VRAM", "SLEEP", "WAKE"}) { s.send(std::string(c) + "\n"); s.until({"VRAM", "ERR"}); }
        s.send("CACHE CLEAR\n");
        s.until({"CACHE", "ERR"});
        CHECK_MSG(s.ask(prompt, 8, "logprobs=5 seed=1").logprobs == base.logprobs, "after all of them the first request has another reply");
        (void) s.quit();
    }
    for (int which = 1; which < 4; ++which)
        for (const auto& [name, r] : kept[0])
            CHECK_MSG(kept[which][name].tokens == r.tokens && kept[which][name].logprobs == r.logprobs, "[%s] %s and %s: different replies", name.c_str(), names[0], names[which]);
    std::printf("%zu kinds of request, each the same in the slot and outside it, with prompt lookup and without\n", kept[0].size());
}

// the drafts a server's log says were confirmed and offered, over its life
std::pair<long, long> drafts(const std::string& log) {
    std::pair<long, long> sum{0, 0};
    const std::string mark = "drafts accepted ";
    for (size_t at = log.find(mark); at != std::string::npos; at = log.find(mark, at + 1)) {
        long confirmed = 0, offered = 0;
        if (std::sscanf(log.c_str() + at + mark.size(), "%ld of %ld", &confirmed, &offered) == 2) { sum.first += confirmed; sum.second += offered; }
    }
    return sum;
}

void lookup() {
    Client plain("plain", {"prompt-cache=0"});
    for (const char* batch : {"batch=1", "batch=0"}) {
        Client s(std::string("lookup-") + batch, {batch, "spec=8"});
        Pair p{s, plain};
        // text that repeats itself: a bias holds the reply to a few tokens, and the drafts it finds are often right and often not
        const std::string few = "logprobs=2 logit_bias=65:12,66:12,67:12,68:12";
        const int n = 48;
        Ids h = Ids{kTurn, 65, 66, 67, 65, 66, 67, 65, 66, 67, 68, 65, 66} + kReplyHeader;
        Ids r = p.ask("a reply that repeats itself", h, -1, few, n);
        Ids on = h + r + Ids{kTurn, 66, 67, 65} + kReplyHeader;
        r = p.ask("the next turn", on, (int) h.size() - 2, few, n);
        p.ask("the same turn again, sampled", on, (int) on.size() - 1, few + " temperature=0.8 top_k=20 seed=6", n);
        p.ask("and thinking until a tag it picks itself", on, (int) on.size() - 1, few + " think_temp=1.5 think_close=68 seed=6 top_k=50", n);
        p.ask("with penalties", on, (int) on.size() - 1, few + " penalty_repeat=1.1 penalty_last_n=16", n);
        // a reply that spells the prompt again, as an edited file does: a grammar holds it to one word of the prompt
        const Ids code = Ids{kTurn} + Ids{'"', 'a', 'l', 'p', 'h', 'a', ' ', 'b', 'r', 'a', 'v', 'o', ' ', 'c', 'h', 'a', 'r', 'l', 'i', 'e', '"'} + kReplyHeader;
        p.ask("one word of the prompt by grammar", code, -1, "logprobs=2 grammar={\"kind\":\"json_schema\",\"schema\":{\"enum\":[\"alpha\\u0020bravo\\u0020charlie\"]}}", 21);
        // text that does not repeat
        p.ask("a reply of its own", Ids{12} + some(90, 21) + kReplyHeader, -1, "logprobs=2", n);
        CHECK_MSG(p.same == 7, "%d replies equal, 7 were asked", p.same);
        (void) s.quit();
        const std::pair<long, long> d = drafts(s.log());
        std::printf("%s: %ld of %ld lookup drafts confirmed\n", batch, d.first, d.second);
        CHECK_MSG(d.first >= 20 && d.second - d.first >= 5, "too few drafts to prove anything: %ld confirmed, %ld taken back", d.first, d.second - d.first);
    }
    CHECK(drafts(plain.log()).second == 0);
}

// a chat of every kind of request that drafts can touch, and its replies from a server without drafts
struct Asked { const char* keys; Ids ids; Reply want; };
constexpr int kDrafted = 32;   // the tokens of a reply
std::vector<Asked> asked_without_drafts() {
    std::vector<Asked> asked;
    Client plain("plain", {"prompt-cache=0"});
    Ids h = Ids{kTurn} + some(30, 1) + kReplyHeader;
    for (const char* keys : {"logprobs=2", "logprobs=2 temperature=1.1 top_k=40 seed=4", "logprobs=2 penalty_repeat=1.3 penalty_last_n=32", "logprobs=2 think_temp=1.2 think_close=68 seed=6 top_k=50",
                             "logprobs=2 grammar={\"kind\":\"json_object\"}", "logprobs=2"}) {
        Asked a{keys, h, plain.ask(h, kDrafted, keys)};
        CHECK_MSG(a.want.ok() && !a.want.tokens.empty(), "[%s] without drafts: %s", keys, a.want.end.c_str());
        h = h + a.want.tokens + turn(11, (uint32_t) h.size()) + kReplyHeader;
        asked.push_back(a);
    }
    return asked;
}
// the chat twice on a server that drafts: every reply the one without. Its log.
std::string asked_with_drafts(const std::string& name, const std::vector<std::string>& options, const std::vector<Asked>& asked) {
    Client s(name, options);
    for (int twice = 0; twice < 2; ++twice)
        for (const Asked& a : asked) {
            const Reply r = s.ask(a.ids, kDrafted, a.keys);
            CHECK_MSG(r.tokens == a.want.tokens && r.logprobs == a.want.logprobs, "%s, [%s]: another reply than without drafts (%s)", name.c_str(), a.keys, r.end.c_str());
        }
    (void) s.quit();
    return s.log();
}

// --draft-log's lines "W rows right lookup ms ms ms chances...": the drafts, how many were right, the windows with times, and the sum of their last time, the drafter's and the commit's.
// The log has three decimals of a millisecond: on a fast device a single last time is printed as 0.000, the sum of them all is not
struct Logged { long windows = 0, drafts = 0, right = 0, timed = 0; double after = 0; };
Logged draft_log(const std::string& file) {
    Logged l;
    std::ifstream f(file);
    for (std::string line; std::getline(f, line);) {
        int rows = 0, right = 0, lookup = 0;
        double before = 0, verify = 0, after = 0;
        if (std::sscanf(line.c_str(), "W %d %d %d %lf %lf %lf", &rows, &right, &lookup, &before, &verify, &after) != 6) continue;
        ++l.windows;
        l.drafts += rows - 1;
        l.right += right;
        l.timed += verify > 0 && after >= 0;
        l.after += after;
    }
    return l;
}

// the drafter in the model's pack (taught_dflash2.hpp: it knows the last replies), opened by the model: checked in every round, then with the rounds the clock says
void pack_drafter(const fs::path& dir) {
    g_files.pack = write_small_model(dir, "raised.basalt", raise_embeddings);
    const std::vector<Asked> asked = asked_without_drafts();
    const Taught t(asked.back().ids + asked.back().want.tokens, 48, N, VOCAB);
    g_files.pack = write_small_model(dir, "with-drafter.basalt", raise_embeddings, in_the_pack(t.pack, t.listed));
    for (const char* batch : {"batch=1", "batch=0"})
        for (const bool timed : {false, true}) {
            const std::string name = std::string("pack-drafter-") + batch + (timed ? "-timed" : "");
            const std::string file = g_files.dir + "/" + name + ".drafts";
            const std::string log = asked_with_drafts(name, {batch, "spec=8", "suffix-draft=0", timed ? "timed=1" : "timed=0", "draft-log=" + file}, asked);
            const std::pair<long, long> d = drafts(log);
            const Logged l = draft_log(file);
            std::printf("%s: %ld of %ld drafts confirmed; --draft-log: %ld windows, %ld of %ld\n", name.c_str(), d.first, d.second, l.windows, l.right, l.drafts);
            CHECK_MSG(l.windows > 0 && l.timed == l.windows && l.after > 0 && l.drafts == d.second && l.right >= d.first, "%s: --draft-log has %ld windows, %ld of them timed, %.3f ms after them",
                      name.c_str(), l.windows, l.timed, l.after);
            CHECK_MSG(!has(log, "drafter failed"), "%s: the drafter failed", name.c_str());
            if (!timed) CHECK_MSG(d.first >= 10 && d.second - d.first >= 10, "%s: too few drafts to prove anything", name.c_str());
        }
}

// a model with a drafter of its own (watched_model.hpp: it knows the texts, and every fourth draft is wrong), through the serve loop and its draft policy
void drafter() {
    const std::vector<Asked> asked = asked_without_drafts();
    const std::string file = g_files.dir + "/texts";
    {
        std::ofstream texts(file);
        for (const Asked& a : asked) texts << write_ids(a.ids + a.want.tokens) << "\n";
    }
    const auto run = [&](const std::string& name, const std::vector<std::string>& options) {
        std::vector<std::string> all{"spec=8", "texts=" + file};
        all.insert(all.end(), options.begin(), options.end());
        const std::string log = asked_with_drafts(name, all, asked);
        const size_t at = log.find("DRAFTER ");
        const std::pair<long, long> d = drafts(log);
        std::printf("%s: %ld of %ld drafts confirmed; %s\n", name.c_str(), d.first, d.second, at == std::string::npos ? "no drafter" : log.substr(at, log.find('\n', at) - at).c_str());
        CHECK_MSG(at != std::string::npos && has(log, " lost=0 ") && has(log, "broken=."), "%s: the drafter was not told of the text as it is", name.c_str());
        CHECK_MSG(d.first >= 100 && d.second - d.first >= 10, "%s: too few drafts to prove anything", name.c_str());
        return log;
    };
    for (const char* batch : {"batch=1", "batch=0"}) {
        CHECK(!has(run(std::string("drafter-") + batch, {batch, "suffix-draft=0"}), "the drafter failed"));
        run(std::string("drafter-and-lookup-") + batch, {batch});
        // it fails once in the middle of a reply: that request goes on without drafts, the next has them again, and the engine lives
        for (const char* fails : {"fail-draft=5", "fail-commit=9"})
            CHECK(has(run(std::string(fails) + "-" + batch, {batch, "suffix-draft=0", fails}), "the drafter failed"));
    }
}

// a client that goes away while its prompt is read: `ids` sent, STOP once the model has read `after` tokens of it, and `next` (when given) right behind, as a waiting request is. The read ends
// at the pass it is in: the tokens read past what was seen when STOP went out are a few passes of 16, for the client sees the progress late.
struct Stopped { int64_t seen = 0, read = 0; double next_first_token_s = 0; Reply next; };
Stopped stop_while_reading(Client& s, const char* what, const Ids& ids, int64_t after, const Ids& next = {}, int pass_rows = kPassRows) {
    using Clock = std::chrono::steady_clock;
    Stopped r;
    s.send(s.head(8, "logprobs=5") + write_ids(ids) + "\n");
    while (r.seen < after) {
        const std::string line = s.until({"PP ", "DONE", "BDONE", "ERR"}).back();
        CHECK_MSG(line.rfind("PP ", 0) == 0, "%s: the read ended before it was stopped: %s", what, line.c_str());
        if (line.rfind("PP ", 0) != 0) return r;
        r.seen = std::atoll(line.c_str() + 3);
    }
    const Clock::time_point stopped = Clock::now();
    s.send("STOP\n" + (next.empty() ? std::string() : s.head(8, "logprobs=5") + write_ids(next) + "\n"));
    const std::string done = s.until({"DONE", "ERR"}).back();
    std::istringstream words(done);
    std::vector<std::string> w{std::istream_iterator<std::string>(words), {}};
    CHECK_MSG(w.size() > 14 && w[5] == "cancel", "%s: the stopped request ended with %s", what, done.c_str());
    if (w.size() > 14) r.read = std::atoll(w[8].c_str()) + std::atoll(w[14].c_str());   // what it reused and what it read
    CHECK_MSG(r.read >= r.seen && r.read <= r.seen + (pass_rows == kPassRows ? 6 : 1) * pass_rows, "%s: stopped at token %lld, the read went on to %lld of %zu", what, (long long) r.seen, (long long) r.read, ids.size());
    if (next.empty()) return r;
    std::vector<std::string> lines = s.until({"T ", "BT ", "ERR"});
    r.next_first_token_s = std::chrono::duration<double>(Clock::now() - stopped).count();
    for (const std::string& l : s.until(s.ends())) lines.push_back(l);
    r.next = s.take(lines);
    return r;
}

void cancel() {
    using Clock = std::chrono::steady_clock;
    Client plain("plain", {"prompt-cache=0"});
    const Ids lone = Ids{13} + some(430, 9), waiting = Ids{12} + some(20, 5) + kReplyHeader;
    const Ids chat = turn(60, 1) + turn(330, 2) + kReplyHeader;   // a long message after a short turn
    const Clock::time_point t0 = Clock::now();
    CHECK(plain.ask(lone, 2, "").ok());
    const double whole_s = std::chrono::duration<double>(Clock::now() - t0).count();
    const Reply want = plain.ask(waiting);
    for (const char* batch : {"batch=1", "batch=0"}) {
        Client s(std::string("cancel-") + batch, {batch, "prompt-cache-every=64"}), turns(std::string("cancel-turns-") + batch, {batch});
        // the request behind a stopped one
        const Stopped a = stop_while_reading(turns, "a prompt with a request behind it", lone, 32, waiting);
        CHECK_MSG(a.next.tokens == want.tokens && a.next.logprobs == want.logprobs && a.next.ok(), "the request behind a stopped one: another reply than a fresh server's (%s)", a.next.end.c_str());
        CHECK_MSG(a.next_first_token_s < whole_s / 2, "the request behind waited %.2f s for its first token, the whole stopped prompt takes %.2f s", a.next_first_token_s, whole_s);
        std::printf("%s: stopped at token %lld, read %lld of %zu; the next request's first token after %.2f s (the whole prompt: %.2f s)\n", batch, (long long) a.seen, (long long) a.read, lone.size(),
                    a.next_first_token_s, whole_s);
        // the same prompt again: it goes on from the last checkpoint before the stop, here the last four multiples of 64 the prompt holds, 192 the first
        Pair p{s, plain};
        const Stopped b = stop_while_reading(s, "a prompt that comes again", lone, 200);
        p.ask("the stopped prompt again", lone, (int) ((b.read - 1) / 64 * 64));
        // without --prompt-cache-every, its default, the checkpoints are the turns' own
        Pair q{turns, plain};
        stop_while_reading(turns, "a chat's long message", chat, 110);
        q.ask("the stopped message again", chat, 61);
        CHECK_MSG(p.same == 1 && q.same == 1, "a prompt asked again after a stop has another reply");
        (void) s.quit();
        (void) turns.quit();
        CHECK_MSG(has(s.log(), "a prompt read was halted"), "%s: the log does not say that a read was halted", batch);
    }
}

// the same with passes of 128 rows, which a stop leaves between two layers: the request behind it and the same prompt again give a fresh server's reply
void cancel_long_passes() {
    constexpr int kLongPass = 128;
    Client plain("plain-long", {"prompt-cache=0"}), s("cancel-long", {"batch=1", "prompt-rows=" + std::to_string(kLongPass)});
    const Ids lone = Ids{13} + some(430, 9), waiting = Ids{12} + some(20, 5) + kReplyHeader;
    const Reply want = plain.ask(waiting);
    const Stopped a = stop_while_reading(s, "a long pass with a request behind it", lone, kLongPass, waiting, kLongPass);
    CHECK_MSG(a.next.ok() && a.next.tokens == want.tokens && a.next.logprobs == want.logprobs, "the request behind a stopped long pass: another reply than a fresh server's (%s)", a.next.end.c_str());
    stop_while_reading(s, "a long pass that comes again", lone, kLongPass, {}, kLongPass);
    Pair p{s, plain};
    p.ask("the prompt stopped in a long pass, again", lone, -1);
    CHECK_MSG(p.same == 1, "a prompt asked again after a stop in a long pass has another reply");
    // a stop that comes between two passes is as good for the replies, but this test is about one inside a pass: on a busy machine it takes another prompt or two
    for (int i = 0; i < 20 && !has(s.log(), "stopped inside the pass"); ++i) stop_while_reading(s, "one more long pass", Ids{14} + some(430, 20 + i), kLongPass, {}, kLongPass);
    (void) s.quit();
    CHECK_MSG(has(s.log(), "stopped inside the pass"), "the log does not say that a read was stopped inside a pass");
    std::printf("passes of %d rows: stopped at token %lld, read %lld of %zu; the next request's first token after %.2f s\n", kLongPass, (long long) a.seen, (long long) a.read, lone.size(), a.next_first_token_s);
}

// The device is lost at the N-th submit, N over the whole of a chat: while a prompt is read, a reply decoded, a checkpoint saved or mounted, a conversation parked or taken back. The request
// that runs ends with the driver's word, the engine ends by itself with a code that is not 0, and nothing after the loss is answered as if it had worked. The server (serve/engine/process.py)
// starts a new engine then.
void lost() {
    const Ids a = turn(40, 1) + turn(30, 2) + kReplyHeader, b = Ids{11} + some(50, 3) + kReplyHeader;
    const std::vector<Ids> asked{a, b, a, a + turn(12, 4) + kReplyHeader};
    std::vector<Reply> want;
    long submits = 0;
    const std::vector<std::string> options{"conversation-cache-mib=64"};
    {
        Client whole("whole", options);
        for (const Ids& ids : asked) want.push_back(whole.ask(ids));
        (void) whole.quit();
        const std::string log = whole.log();
        submits = std::atol(log.c_str() + log.rfind("SUBMITS ") + 8);
    }
    CHECK_MSG(submits > 60, "%ld submits in the whole chat", submits);
    const int points = 24;
    for (int k = 0; k < points; ++k) {
        const long from = 1 + submits * k / points;
        std::vector<std::string> with = options;
        with.push_back("lost-from=" + std::to_string(from));
        if (k % 2 == 1) with.push_back("batch=0");
        const std::string name = "lost-" + std::to_string(from);
        Client s(name, with);
        // the replies before it, each as with the device whole; then the one request that fails, with the engine's reason
        size_t done = 0;
        std::string error;
        for (; done < asked.size() && error.empty(); ++done) {
            s.send(s.head(8, "logprobs=5") + write_ids(asked[done]) + "\n");
            std::vector<std::string> lines;
            const bool open = s.read_until(s.ends(), lines);
            CHECK_MSG(open, "%s: the engine ended without a word to the client", name.c_str());
            if (!open) break;
            if (lines.back().rfind("ERR", 0) == 0) { error = lines.back(); break; }
            const Reply r = s.take(lines);
            CHECK_MSG(r.tokens == want[done].tokens && r.logprobs == want[done].logprobs, "%s: reply %zu is another than with the device whole", name.c_str(), done);
        }
        CHECK_MSG(done < asked.size(), "%s: every request was answered", name.c_str());
        if (done == asked.size()) continue;
        const int code = s.ends_by_itself();
        CHECK_MSG(code == 1, "%s: the engine ended with %d (-1: it goes on with the lost device)", name.c_str(), code);
        const std::string log = s.log();
        CHECK_MSG(has(log, "error: ") && has(log, "VK_ERROR_DEVICE_LOST"), "%s: the log has no error line that names the lost device", name.c_str());
        std::printf("lost at submit %3ld of %ld: %zu replies before it, exit %d, %s\n", from, submits, done, code, error.substr(0, 170).c_str());
    }
}

void restart() {
    const std::string disk = g_files.dir + "/conversations";
    fs::create_directories(disk);
    Client fp16("plain-fp16", {"prompt-cache=0"}), int8("plain-int8", {"prompt-cache=0", "int8=1"});
    Ids h = Ids{11} + some(120, 1) + kReplyHeader;
    const auto run = [&](const char* what, int with_int8, int least, const char* logged) {
        Client s(what, {"disk=" + disk, "int8=" + std::to_string(with_int8)});
        Pair p{s, with_int8 != 0 ? int8 : fp16};
        const Ids r = p.ask(what, h, least);
        (void) s.quit();   // every conversation the process holds goes to the disk
        CHECK_MSG(has(s.log(), logged), "%s: the log does not say \"%s\"", what, logged);
        CHECK_MSG(has(s.log(), "MiB of RAM") && !has(s.log(), "page-locked"), "%s: the checkpoints of a session on this backend are not in plain RAM", what);
        h = h + r + turn(10, (uint32_t) h.size()) + kReplyHeader;
    };
    run("fp16", 0, -1, "");
    run("fp16-again", 0, 100, "");
    run("then-int8", 1, -1, "KV format 0, this start keeps format 1");
    run("int8-again", 1, 100, "");
    run("then-fp16", 0, -1, "KV format 1, this start keeps format 0");
}

// ---------------------------------------------------------------------------------------------------------------- several requests at once (--max-running)

using Clock = std::chrono::steady_clock;

// the replies of an engine with several slots, sorted as the server sorts them: a slot's lines name it, and a refusal is the request's that was sent last
struct Slots {
    Client& s;
    std::vector<Reply> r;
    std::vector<int> done;                 // of each slot: its request ended
    std::vector<std::pair<int, Clock::time_point>> came;   // the slot of each token, and when
    std::string refused;                   // the last ERR line
    long parts = 0, gave_way_at = -1;      // progress lines of prompt reads; the tokens a read had when it gave way
    Reply admitted;                        // what an admission has given whose slot is not named yet
    explicit Slots(Client& c, int n) : s(c), r((size_t) n), done((size_t) n, 1) {}
    void ask(int slot, const Ids& ids, int n, const std::string& keys) {
        r[(size_t) slot] = {};
        done[(size_t) slot] = 0;
        s.send("BGEN " + std::to_string(slot) + " " + std::to_string(n) + " " + keys + (keys.empty() ? "" : " ") + write_ids(ids) + "\n");
    }
    // the next line of the engine
    void line() {
        const std::string l = s.until({""}).back();
        std::istringstream in(l);
        std::string word;
        int slot = -1;
        in >> word;
        if (word == "ERR") refused = l;
        if (word == "PP") ++parts;
        if (word == "YIELDED") in >> slot >> gave_way_at, done[(size_t) std::clamp(slot, 0, (int) r.size() - 1)] = 1;
        // the token an admission reads comes before the line that names its slot: BADM <slot> <2: none yet, 1: the reply goes on in the slot, 0: that was all>
        if (word == "T") for (int t; in >> t;) admitted.tokens.push_back(t);
        else if (word == "P") { std::string rest; std::getline(in, rest); admitted.logprobs.push_back(rest); }
        if (word != "BT" && word != "BP" && word != "BDONE" && word != "BADM") return;
        in >> slot;
        CHECK_MSG(slot >= 0 && slot < (int) r.size(), "a line of no slot: %s", l.c_str());
        Reply& to = r[(size_t) std::clamp(slot, 0, (int) r.size() - 1)];
        if (word == "BADM") {
            int goes_on = 0;
            in >> goes_on;
            if (!admitted.tokens.empty()) came.emplace_back(slot, Clock::now());
            to = std::exchange(admitted, {});
            if (goes_on == 0) to.end = l, done[(size_t) slot] = 1;
            return;
        }
        if (word == "BT") for (int t; in >> t;) to.tokens.push_back(t), came.emplace_back(slot, Clock::now());
        else if (word == "BP") { std::string rest; std::getline(in, rest); to.logprobs.push_back(rest); }
        else to.end = l, done[(size_t) slot] = 1;
    }
    template <class F> void until(F enough) { while (!enough()) line(); }
    void tokens(int slot, size_t n) { until([&] { return r[(size_t) slot].tokens.size() >= n || done[(size_t) slot]; }); }
    void all() { until([&] { return std::all_of(done.begin(), done.end(), [](int d) { return d != 0; }); }); }
};

struct Alone { Ids ids; int n; std::string keys; Reply want; };   // a request, and its reply from an engine that runs nothing beside it

// the reply is the request's alone; of one that was cancelled, its beginning
void as_alone(const char* name, const char* what, const Reply& got, const Alone& a, bool cut = false) {
    const auto begins = [](const auto& x, const auto& whole) { return x.size() <= whole.size() && std::equal(x.begin(), x.end(), whole.begin()); };
    const bool same = cut ? begins(got.tokens, a.want.tokens) && begins(got.logprobs, a.want.logprobs) && got.tokens.size() >= 3 && has(got.end, "cancel")
                          : got.tokens == a.want.tokens && got.logprobs == a.want.logprobs && (int) got.tokens.size() == a.n;
    CHECK_MSG(same, "%s, %s: %zu of %d tokens, %s (%s)", name, what, got.tokens.size(), a.n, begins(got.tokens, a.want.tokens) ? "the same text" : "ANOTHER TEXT", got.end.c_str());
}

void slots_as_alone(const std::string& spec, const std::vector<Alone>& a) {
    const std::string name = "slots-spec" + spec;
    Client s(name, {"batch=4", "spec=" + spec});
    Slots at(s, 4);
    at.ask(0, a[0].ids, a[0].n, a[0].keys);
    at.ask(1, a[1].ids, a[1].n, a[1].keys);   // ends at its length while the others go on
    at.ask(2, a[2].ids, a[2].n, a[2].keys);
    at.tokens(2, 3);
    s.send("BSTOP 2\n");
    at.until([&] { return at.done[2] != 0; });
    as_alone(name.c_str(), "a cancelled request", at.r[2], a[2], true);
    CHECK_MSG(!at.done[0], "the first request ended before anything happened beside it");
    // two the engine refuses, while the others run
    const std::vector<std::pair<Ids, std::string>> bad{{a[3].ids, "temperature=-1"}, {Ids{14} + some(kCells + 40, 10), ""}};
    for (size_t k = 0; k < bad.size(); ++k) {
        at.refused.clear();
        at.ask(3, bad[k].first, 5, bad[k].second);
        at.until([&] { return !at.refused.empty(); });
        CHECK_MSG(has(at.refused, k == 0 ? "temperature" : "context_overflow"), "%s: refused with \"%s\"", name.c_str(), at.refused.c_str());
        at.done[3] = 1;
    }
    at.ask(2, a[3].ids, a[3].n, a[3].keys);   // in the slot the cancelled one left
    at.ask(3, a[4].ids, a[4].n, a[4].keys);
    at.all();
    as_alone(name.c_str(), "a request through all of it", at.r[0], a[0]);
    as_alone(name.c_str(), "a request that reaches its length", at.r[1], a[1]);
    as_alone(name.c_str(), "a request in a cancelled one's slot", at.r[2], a[3]);
    as_alone(name.c_str(), "a request after two refusals", at.r[3], a[4]);
    size_t turns = 0;
    for (size_t i = 1; i < at.came.size(); ++i) turns += at.came[i].first != at.came[i - 1].first;
    std::printf("%s: %zu tokens in four slots, %zu times another slot's after one\n", name.c_str(), at.came.size(), turns);
    CHECK_MSG(turns > at.came.size() / 4, "%s: the slots did not take turns", name.c_str());
    (void) s.quit();
}

// a long prompt beside a running reply: the reply's tokens go on coming while it is read
void slots_long_prompt(const Alone& running, const Alone& longer) {
    Client s("slots-long", {"batch=2", "timed=1"});
    Slots at(s, 2);
    at.ask(0, running.ids, running.n, running.keys);
    at.tokens(0, 2);
    const Clock::time_point t0 = Clock::now();
    const size_t before = at.r[0].tokens.size();
    at.ask(1, longer.ids, longer.n, longer.keys);
    at.tokens(1, 1);
    const double read_s = std::chrono::duration<double>(Clock::now() - t0).count();
    const size_t during = at.r[0].tokens.size() - before;
    double gap = 0;
    Clock::time_point last = t0;
    for (const auto& [slot, when] : at.came)
        if (slot == 0 && when > t0) gap = std::max(gap, std::chrono::duration<double>(when - last).count()), last = when;
    at.all();
    as_alone("slots-long", "the running reply", at.r[0], running);
    as_alone("slots-long", "the long prompt's reply", at.r[1], longer);
    std::printf("a prompt of %zu tokens beside a running reply: read in %.2f s, %zu tokens of the reply meanwhile, the longest wait between two %.2f s\n", longer.ids.size(), read_s, during, gap);
    CHECK_MSG(during >= 2, "%zu tokens of the running reply while a prompt of %zu was read", during, longer.ids.size());
    (void) s.quit();
}

// a long prompt that gives way to a short request, as the server asks where one waits (BYIELD): the short one is answered first, and the long one goes on where it stopped
void slots_give_way(const Alone& longer, const Alone& quick) {
    Client s("slots-give-way", {"batch=2"});
    Slots at(s, 2);
    at.ask(0, longer.ids, longer.n, longer.keys);
    at.until([&] { return at.parts > 0 || at.done[0]; });
    s.send("BYIELD 0\n");
    at.until([&] { return at.done[0] != 0; });
    CHECK_MSG(at.gave_way_at > 0 && at.gave_way_at < (long) longer.ids.size() - 1, "the long prompt gave way at %ld of %zu tokens", at.gave_way_at, longer.ids.size());
    at.ask(1, quick.ids, quick.n, quick.keys);
    at.tokens(1, 1);
    at.ask(0, longer.ids, longer.n, longer.keys);
    at.all();
    as_alone("slots-give-way", "the short request", at.r[1], quick);
    as_alone("slots-give-way", "the long prompt's reply", at.r[0], longer);
    const long read = s.quit(), whole = (long) (longer.ids.size() + quick.ids.size()) + longer.n + quick.n;
    std::printf("a prompt of %zu tokens gave way at %ld: %ld tokens read in all, %ld by the two alone\n", longer.ids.size(), at.gave_way_at, read, whole);
    CHECK_MSG(read <= whole, "%ld tokens read of %ld: the long prompt began again", read, whole);
}

// a prompt that begins as a running request's does goes on from that one's checkpoint, through the conversation cache
void slots_shared_start(const Alone& one, const Alone& two, size_t shared) {
    Client s("slots-shared", {"batch=2", "conversation-cache-mib=64"});
    Slots at(s, 2);
    at.ask(0, one.ids, one.n, one.keys);
    at.tokens(0, 2);
    at.ask(1, two.ids, two.n, two.keys);
    at.all();
    as_alone("slots-shared", "the first", at.r[0], one);
    as_alone("slots-shared", "the second", at.r[1], two);
    const long read = s.quit(), whole = (long) (one.ids.size() + two.ids.size()) + one.n + two.n;
    std::printf("two prompts that share their first %zu tokens: %ld tokens read, %ld without sharing\n", shared, read, whole);
    CHECK_MSG(read <= whole - (long) shared + 4, "%ld tokens read of %ld: nothing was shared", read, whole);
}

void slots() {
    const Ids system = turn(40, 1);
    std::vector<Alone> a{{turn(30, 2) + kReplyHeader, 60, "logprobs=5", {}},
                         {turn(45, 3) + kReplyHeader, 9, "logprobs=5", {}},
                         {turn(20, 4) + kReplyHeader, 90, "logprobs=5", {}},
                         {turn(70, 5) + kReplyHeader, 12, "logprobs=5 temperature=1.1 top_k=40 seed=4", {}},
                         {turn(33, 6) + kReplyHeader, 14, "logprobs=5", {}},
                         {Ids{13} + some(330, 9) + kReplyHeader, 6, "logprobs=5", {}},
                         {system + turn(25, 7) + kReplyHeader, 40, "logprobs=5", {}},
                         {system + turn(31, 8) + kReplyHeader, 8, "logprobs=5", {}}};
    {
        Client plain("slots-plain", {"prompt-cache=0"});
        for (Alone& x : a) {
            x.want = plain.ask(x.ids, x.n, x.keys);
            CHECK_MSG(x.want.ok() && (int) x.want.tokens.size() == x.n, "alone: %s", x.want.end.c_str());
        }
    }
    for (const char* spec : {"0", "8"}) slots_as_alone(spec, a);
    slots_long_prompt(a[0], a[5]);
    slots_give_way(a[5], a[1]);
    slots_shared_start(a[6], a[7], system.size());
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> a(argv, argv + argc);
    if (a.size() >= 4 && a[1] == "--serve") {
        for (size_t i = 4; i < a.size(); ++i) g_opt[a[i].substr(0, a[i].find('='))] = a[i].substr(a[i].find('=') + 1);
        return serve(a[2], a[3]);
    }
    synth::TempDir dir;
    g_files = {a[0], write_small_model(dir.path), write_tokenizer(dir.path), fs::path(dir.path).string()};
    const std::string mode = a.size() > 1 ? a[1] : "requests";
    if (mode == "chat") chat(a.size() > 2 ? a[2] : "fp16");
    else if (mode == "restart") restart();
    else if (mode == "lookup") lookup();
    else if (mode == "drafter") drafter();
    else if (mode == "pack-drafter") pack_drafter(dir.path);
    else if (mode == "cancel") { cancel(); cancel_long_passes(); }
    else if (mode == "lost") lost();
    else if (mode == "slots") slots();
    else requests();
    return finish(("serve_loop_vulkan_test " + mode).c_str());
}
