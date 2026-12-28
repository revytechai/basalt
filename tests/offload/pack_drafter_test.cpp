// tests/offload/pack_drafter_test.cpp - the drafter a pack carries, beside the model that reads the pack (VulkanOptions::drafter, read_pack_drafter), on a Vulkan device over the small model
// of model_vulkan_test and the small drafter of dflash2_pack.hpp. Its weights are random here, so what it drafts depends on every hidden state it reads.
//
//   * what a start does with each kind of drafter a pack may carry: taken, or named by its kind in a warning and in the active line, or refused where the command line asks for it;
//   * the plan counts what the drafter takes, and nothing without one;
//   * the drafts and their chances are the same bits whether the model read the text one token a step, or in windows with wrong drafts taken back: the rows kept are the text's, each once;
//   * the options that do not go with a drafter are refused in words, dense_tokens first of all.
#include "taught_dflash2.hpp"

#include "basalt/models/qwen4a3b/dflash2_pass.hpp"
#include "basalt/models/qwen4a3b/op_options.hpp"

#include <functional>
#include <stdexcept>

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
using namespace tiny;

namespace {

using Ids = std::vector<int32_t>;
constexpr int kText = 90;   // past the drafter's window of 64
std::string g_path;

basalt::offload::Pack pack_at(const std::string& path) {
    basalt::offload::Pack pack;
    std::string why;
    CHECK_MSG(basalt::offload::read_pack(path, modelpack::kProfile, pack, why), "%s: %s", path.c_str(), why.c_str());
    return pack;
}
std::shared_ptr<const q4::Dflash2Weights> drafter_of(const std::string& path) {
    const q4::PackDrafter d = q4::read_pack_drafter(pack_at(path));
    CHECK_MSG(d.refused.empty() && (d.kind == "DFlash 2") == (d.weights != nullptr), "%s: %s, %s", path.c_str(), d.kind.c_str(), d.refused.c_str());
    return d.weights;
}

q4::VulkanOptions options() {
    q4::VulkanOptions o;
    o.expert_card_slots = E;
    o.max_cells = 128;
    o.prefill_chunk = 8;
    o.rewind_windows = 1;
    return o;
}

struct Model {
    Env e;
    q4::VulkanModel m;
    std::string why;
    explicit Model(const q4::VulkanOptions& o) {
        open_or_skip(e);
        CHECK_MSG(m.open(*e.dev, modelpack::kProfile, g_path, o, why), "open: %s", why.c_str());
    }
    // `rows` tokens of `t` from its position on, the last `wrong` of them wrong drafts, which are taken back; the drafter reads the others
    void read(const Ids& t, int rows, int wrong) {
        const int pos = m.position(), kept = rows - wrong;
        Ids in(t.begin() + pos, t.begin() + pos + rows);
        for (int i = kept; i < rows; ++i) in[(size_t) i] ^= 1;
        std::vector<int> picks;
        int pick = 0;
        m.arm_rewind(true);
        const bool ok = rows == 1 ? m.step(in[0], nullptr, pick, why, nullptr) : m.step_batch(in.data(), rows, HeadRows::All, nullptr, &picks, why, nullptr);
        m.arm_rewind(false);
        CHECK_MSG(ok && (wrong == 0 || m.rewind_to(pos + kept, why)) && m.drafter()->commit(pos, kept, why), "%d rows at %d: %s", rows, pos, why.c_str());
    }
};

struct Drafts {
    Ids ids;
    std::vector<float> chance;
    bool operator==(const Drafts& o) const { return ids == o.ids && chance.size() == o.chance.size() && std::memcmp(chance.data(), o.chance.data(), chance.size() * 4) == 0; }
};
Drafts drafts(Model& v, int32_t anchor) {
    int n = v.m.drafter()->block();
    Drafts d{Ids((size_t) n), std::vector<float>((size_t) n)};
    CHECK_MSG(v.m.drafter()->begin(anchor, v.m.position(), n, v.why) && v.m.drafter()->end(d.ids.data(), d.chance.data(), n, v.why) && n == 7, "drafts: %s", v.why.c_str());
    return d;
}

void any_windows(const std::shared_ptr<const q4::Dflash2Weights>& w) {
    q4::VulkanOptions o = options();
    q4::draft_with(o, w);
    CHECK((o.hidden_layers == std::vector<int>{2, 0, 1}));
    Model steps(o), windows(o);
    std::mt19937 rng(21);
    Ids t((size_t) kText + 8), other;
    for (int32_t& x : t) x = (int32_t) (rng() % VOCAB);
    const int shapes[][2] = {{8, 0}, {8, 5}, {1, 0}, {8, 7}, {5, 2}, {8, 0}, {2, 1}, {8, 3}};   // rows, and how many of them wrong
    int compared = 0;
    for (size_t i = 0; windows.m.position() < kText; ++i) {
        windows.read(t, shapes[i % std::size(shapes)][0], shapes[i % std::size(shapes)][1]);
        while (steps.m.position() < windows.m.position()) steps.read(t, 1, 0);
        const int32_t anchor = t[(size_t) windows.m.position()];
        const Drafts a = drafts(steps, anchor), b = drafts(windows, anchor);
        CHECK_MSG(a == b, "at %d the drafts differ with the windows the text was read in", windows.m.position());
        ++compared;
    }
    // one token of the text another: other drafts or other chances, so the hidden states count
    const Drafts was = drafts(steps, t[0]);
    other = t;
    other[(size_t) steps.m.position() - 3] ^= 1;
    Model o2(o);
    while (o2.m.position() < steps.m.position()) o2.read(other, 1, 0);
    CHECK_MSG(!(drafts(o2, t[0]) == was), "another text, the same drafts and chances");
    std::printf("%d blocks of 7 drafts, the same bits from steps and from windows\n", compared);
}

void planned(const std::shared_ptr<const q4::Dflash2Weights>& w) {
    q4::VulkanOptions with = options(), kept = options();
    q4::draft_with(with, w);
    kept.hidden_layers = with.hidden_layers;
    Model none(options()), rows(kept), v(with);
    CHECK(none.m.drafter() == nullptr && none.m.memory().drafter == 0 && rows.m.drafter() == nullptr);
    CHECK(v.m.drafter() != nullptr && v.m.memory().drafter == q4::Dflash2Pass::plan_bytes(*w, VOCAB) && v.m.memory().drafter > w->bf16_bytes());
    CHECK(v.m.memory().device_total() == rows.m.memory().device_total() + v.m.memory().drafter);
    CHECK(has(v.m.startup(), "the pack's DFlash 2 drafter") && !has(none.m.startup(), "drafter") && v.m.drafter()->kind() == "DFlash 2");
}

void refuses(const std::shared_ptr<const q4::Dflash2Weights>& w) {
    const auto refused = [&](const char* word, const std::function<void(q4::VulkanOptions&)>& change) {
        Env e;
        open_or_skip(e);
        q4::VulkanModel m;
        q4::VulkanOptions o = options();
        q4::draft_with(o, w);
        change(o);
        std::string why;
        CHECK_MSG(!m.open(*e.dev, modelpack::kProfile, g_path, o, why) && has(why, word), "not refused for %s: %s", word, why.c_str());
        std::printf("refused: %s\n", why.c_str());
    };
    refused("dense_tokens_min_rows", [](q4::VulkanOptions& o) { o.dense_tokens = true; o.dense_tokens_min_rows = 2; });   // the form would run in a drafting window
    refused("rewind_windows", [](q4::VulkanOptions& o) { o.rewind_windows = 0; });
    refused("prefill_chunk", [](q4::VulkanOptions& o) { o.prefill_chunk = 1; });
    refused("hidden_layers", [](q4::VulkanOptions& o) { o.hidden_layers = {0, 1, 2}; });
    // dense_tokens without a drafter runs as it did
    q4::VulkanOptions o = options();
    o.dense_tokens = true;
    Model plain(o);
    // beside a drafter at the default minimum (64 rows: prompt chunks only) dense_tokens opens: a drafting window takes the plain form (#2968)
    q4::VulkanOptions od = options();
    q4::draft_with(od, w);
    od.dense_tokens = true;
    Model beside(od);
}

// what a start with --spec 8 and --drafter `asked` says; `ran`: it starts, `took`: with the pack's drafter
struct Start { bool ran = false, took = false; q4::Drafting said; std::string why; };
Start start(const basalt::offload::Pack& pack, const char* asked, int spec = 8) {
    Start s;
    q4::VulkanOptions o = options();
    s.ran = q4::plan_drafting(pack, asked, spec, o, s.said, s.why);
    s.took = o.drafter != nullptr;
    CHECK(s.took == !o.hidden_layers.empty());
    std::printf("--drafter '%s' --spec %d: %s | drafts: %s\n", asked, spec, s.ran ? s.said.line.c_str() : ("REFUSED " + s.why).c_str(), s.said.drafts.c_str());
    return s;
}

// a drafter this backend does not run is named by its kind wherever the start reports, and refused where the command line asks for it
void other_kinds(const std::filesystem::path& dir) {
    const dflash2_pack::Drafter d(N, VOCAB);
    const struct { const char* kind; const char* reason; modelpack::Beside beside; } others[] = {
        {"DFlash 2 over the streams' mean (mean_layers)", "block inputs", in_the_pack(d, {}, {{"target_layers", ""}, {"mean_layers", "[2, 1]"}})},
        {"DFlash 2", "window", in_the_pack(d, {}, {{"window", "-1"}})},
        {"MTP", "only DFlash 2", {"", {{"mtp/dense", "x"}}}},
        {"DMTP", "only DFlash 2", {"", {{"mtp/dense", "x"}, {"dmtp", "x"}}}}};
    for (const auto& c : others) {
        const basalt::offload::Pack pack = pack_at(write_small_model(dir, "other-drafter.basalt", {}, c.beside));
        const Start s = start(pack, ""), asked = start(pack, "dflash2");
        CHECK_MSG(s.ran && !s.took && s.said.line.rfind("WARNING", 0) == 0 && has(s.said.line, c.kind) && has(s.said.line, c.reason) && has(s.said.line, "drafting runs without it"), "%s: %s", c.kind, s.said.line.c_str());
        CHECK_MSG(has(s.said.drafts, c.kind) && has(s.said.drafts, "prompt lookup alone"), "%s: the active line says: %s", c.kind, s.said.drafts.c_str());
        CHECK_MSG(!asked.ran && has(asked.why, "--drafter dflash2") && has(asked.why, c.kind) && has(asked.why, c.reason), "%s, asked for by name: %s", c.kind, asked.why.c_str());
    }
}

// a pack with the drafter that runs, and one with none
void starts(const std::filesystem::path& dir) {
    const Start own = start(pack_at(g_path), ""), named = start(pack_at(g_path), "dflash2");
    CHECK(own.ran && own.took && has(own.said.line, "DFlash 2") && has(own.said.line, "7 drafts") && has(own.said.drafts, "DFlash 2") && !has(own.said.line, "WARNING"));
    CHECK(named.ran && named.took && named.said.line == own.said.line);
    const basalt::offload::Pack none = pack_at(write_small_model(dir, "no-drafter.basalt"));
    CHECK(start(none, "").ran && !start(none, "").took && !start(none, "dflash2").ran);
    for (const char* other : {"mtp", "dmtp"}) CHECK(!start(pack_at(g_path), other).ran);
    const Start off = start(pack_at(g_path), "dflash2", 1);
    CHECK(off.ran && !off.took && has(off.said.line, "WARNING") && off.said.drafts == "off" && start(none, "", 1).said.line.empty());
    CHECK(has(q4::active_line(options(), E, own.said.drafts), "drafts: DFlash 2") && has(q4::active_line(options(), E), "drafts: off"));
}

// The fixture that teaches the small drafter a text: a text it cannot teach is refused before it is read out of bounds
void taught_refuses() {
    const Ids text{1, 2, 3, 4, 5};
    const int32_t known = 1 << dflash2_pack::RANK;
    const auto refuses = [](const std::function<void()>& f) {
        try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
        return false;
    };
    CHECK_MSG(refuses([&] { Taught t(text, 0); }), "a reply of no tokens was taken");
    CHECK_MSG(refuses([&] { Taught t(text, -1); }), "a reply of -1 tokens was taken");
    CHECK_MSG(refuses([&] { Taught t(text, (int) text.size() + 1); }), "a reply longer than the text was taken");
    CHECK_MSG(refuses([&] { Taught t({}, 1); }), "a text with no tokens was taken");
    CHECK_MSG(refuses([&] { Taught t({1, 2, known}, 2); }), "a token outside the known ones was taken");
    CHECK_MSG(refuses([&] { Taught t({-1, 2, 3}, 2); }), "a token below zero was taken");
    Taught good(text, 3);   // a text the fixture can teach
    CHECK(good.listed.size() >= 16);
}

}  // namespace

int main() {
    synth::TempDir dir;
    CHECK(drafter_of(write_small_model(dir.path)) == nullptr);
    g_path = write_small_model(dir.path, "with-drafter.basalt", {}, in_the_pack(dflash2_pack::Drafter(N, VOCAB), {}));
    const std::shared_ptr<const q4::Dflash2Weights> w = drafter_of(g_path);
    CHECK(w != nullptr);
    if (w != nullptr) {
        any_windows(w);
        planned(w);
        refuses(w);
    }
    starts(dir.path);
    other_kinds(dir.path);
    taught_refuses();
    return finish("pack_drafter_test");
}
