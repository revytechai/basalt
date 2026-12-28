// tests/offload/window_bits_test.cpp - a token gets the same bits alone and in a window of drafts, whatever forms of the kernels run and however the window is taken back: over small packs in the
// real layout (model_pack.hpp), on a Vulkan device. This is what lets a drafter change the speed of a text and never the text.
//
// A text is read token by token with the default kernels, once: every score, the device's pick, and the running state at the end. Then for every set of options it is read again
//   * token by token: the options give the default kernels' bits;
//   * its beginning in chunks, then in windows of 8 rows whose drafts are right up to a point and wrong after it, the rows after it taken back, and one token alone after each window: every row
//     kept has the same scores and the same pick, and the state at the end is the same.
// With one window kept the undo log lets the state change places, with two it copies: both, and the shaders that ran say which it was. An option the device does not run (the shuffle tree needs
// subgroups 32 wide) is named, for this proves nothing about it.
//   window_bits_test nvfp4 | stq
#include "watched_model.hpp"
#include "stq_blobs.hpp"

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
using namespace tiny;

namespace {

constexpr int kPrompt = 21, kWindows = 8, kRows = 8, kCells = 96;
using Ids = std::vector<int32_t>;

int right_of(int window) { return (window * 3 + 7) % 8; }   // the right drafts of 7: 7, 2, 5, 0, 3, 6, 1, 4
int text_length() {
    int n = kPrompt;
    for (int w = 0; w < kWindows; ++w) n += right_of(w) + 2;   // a window's kept rows, and the token after it
    return n;
}

struct Row { std::vector<float> scores; int pick = -1; };
struct Read {   // what a reading of the text left
    std::vector<Row> rows;   // of every token; empty where the reading asked for none
    std::vector<uint8_t> state;
    std::string why;
    uint64_t moved = 0;      // the dispatches of the shaders that write the state elsewhere
};

uint64_t moved_so_far(const VulkanDevice& dev) { return dev.shader_dispatches(ShaderId::GdnStepNormOut) + dev.shader_dispatches(ShaderId::GdnConvSiluL2Out); }

struct Reader {
    VulkanDevice& dev;
    q4::VulkanModel m;
    Read got;
    bool ok = false;
    Reader(VulkanDevice& d, const std::string& path, const q4::VulkanOptions& o) : dev(d) {
        CHECK(dev.select_kernels(KernelChoices{}).ok);   // not what the model before asked for
        ok = m.open(dev, modelpack::kProfile, path, o, got.why);
        got.rows.resize((size_t) text_length());
        got.moved = moved_so_far(dev);
    }
    void token(const Ids& t, int at) {
        Row& r = got.rows[(size_t) at];
        ok = ok && m.step(t[(size_t) at], &r.scores, r.pick, got.why);
    }
    Read done() {
        got.state.resize((size_t) m.running_bytes());
        ok = ok && m.save_running(got.state.data(), got.state.size(), got.why);
        if (!ok && got.why.empty()) got.why = "failed";
        if (ok) got.why.clear();
        got.moved = moved_so_far(dev) - got.moved;
        return std::move(got);
    }
};

Read by_tokens(VulkanDevice& dev, const std::string& path, const q4::VulkanOptions& o, const Ids& t) {
    Reader r(dev, path, o);
    for (int i = 0; i < text_length(); ++i) r.token(t, i);
    return r.done();
}

Read by_windows(VulkanDevice& dev, const std::string& path, const q4::VulkanOptions& o, const Ids& t) {
    Reader r(dev, path, o);
    Row& last = r.got.rows[kPrompt - 1];
    r.ok = r.ok && r.m.prefill(t.data(), kPrompt, &last.scores, last.pick, r.got.why);
    int at = kPrompt;
    for (int w = 0; w < kWindows && r.ok; ++w) {
        const int kept = right_of(w) + 1;
        Ids in(t.begin() + at, t.begin() + at + kept);
        while ((int) in.size() < kRows) in.push_back((int32_t) ((in.back() * 5 + 3) % VOCAB));   // wrong drafts, which name other experts too
        std::vector<float> scores;
        std::vector<int> picks;
        r.m.arm_rewind(true);
        r.ok = r.m.step_batch(in.data(), kRows, HeadRows::All, &scores, &picks, r.got.why);
        r.m.arm_rewind(false);
        for (int i = 0; i < kept && r.ok; ++i) r.got.rows[(size_t) (at + i)] = {std::vector<float>(scores.begin() + i * VOCAB, scores.begin() + (i + 1) * VOCAB), picks[(size_t) i]};
        at += kept;
        if (kept < kRows) r.ok = r.ok && r.m.rewind_to(at, r.got.why);
        r.token(t, at++);
    }
    return r.done();
}

size_t g_rows = 0;
void same(const Read& got, const Read& want, const std::string& what) {
    CHECK_MSG(got.why.empty(), "%s: %s", what.c_str(), got.why.c_str());
    int scores = 0, picks = 0, compared = 0;
    for (size_t i = 0; i < got.rows.size(); ++i) {
        if (got.rows[i].scores.empty()) continue;
        ++compared;
        scores += got.rows[i].scores.size() != (size_t) VOCAB || want.rows[i].scores.size() != (size_t) VOCAB || !same_bits(got.rows[i].scores.data(), want.rows[i].scores.data(), VOCAB);
        picks += got.rows[i].pick != want.rows[i].pick;
    }
    CHECK_MSG(compared > kWindows && scores == 0 && picks == 0 && got.state == want.state, "%s: of %d rows %d have other scores and %d another pick; the state at the end is %s", what.c_str(), compared, scores, picks,
              got.state == want.state ? "the same" : "ANOTHER");
    g_rows += (size_t) compared;
}

struct Set { const char* name; std::function<void(q4::VulkanOptions&)> turn_on; const char* plan = ""; };   // plan: the word of describe_plan() that shows it, where it is a kernel's

/// A set of options that turns on one option with a value: the option's field, the value it takes, and the word of describe_plan() that shows it.
template <typename T>
Set one_option(const char* name, T q4::VulkanOptions::*field, T value, const char* plan = "") {
    return {name, [field, value](q4::VulkanOptions& o) { o.*field = value; }, plan};
}

std::vector<Set> sets(bool stq) {
    using modelpack::every_option;
    std::vector<Set> all = {{"the default kernels", [](q4::VulkanOptions&) {}, ""}, {"every option of model_run but dense tokens and fusion", every_option, "hazard_barriers=1"},
                            {"the same and fusion", [](q4::VulkanOptions& o) { every_option(o), o.fusion = true; }, "fusion=1"},
                            {"the same, int8 K and V", [](q4::VulkanOptions& o) { every_option(o), o.kv_int8 = true; }, "attend_lanes=1"}};
    if (stq) return all;
    const std::vector<Set> alone = {one_option("expert rows 8", &q4::VulkanOptions::expert_rows, 8, "expert_rows=8"),
                                    one_option("expert rows 4", &q4::VulkanOptions::expert_rows, 4, "expert_rows=4"),
                                    {"shuffle tree", [](q4::VulkanOptions& o) { o.expert_rows = 8, o.shuffle_tree = true; }, "rows8_shuf"},
                                    one_option("dense rows 4", &q4::VulkanOptions::dense_rows, true, "bf16_rows=4"),
                                    one_option("attend lanes", &q4::VulkanOptions::attend_lanes, true, "attend_lanes=1"),
                                    one_option("overlap", &q4::VulkanOptions::hazard_barriers, true, "hazard_barriers=1"),
                                    one_option("flush layers", &q4::VulkanOptions::flush_layers, 2),
                                    one_option("ple late", &q4::VulkanOptions::ple_late, true),
                                    one_option("argmax split", &q4::VulkanOptions::argmax_split, true, "argmax_split=1"),
                                    one_option("route rank", &q4::VulkanOptions::route_rank, true, "route_rank=1"),
                                    one_option("act lanes", &q4::VulkanOptions::act_lanes, true, "act_lanes=1"),
                                    one_option("fusion", &q4::VulkanOptions::fusion, true, "fusion=1"),
                                    one_option("dense tokens", &q4::VulkanOptions::dense_tokens, true, "dense_tok_i8"),
                                    {"half the experts on the host", [](q4::VulkanOptions& o) { every_option(o), o.expert_card_slots = E / 2; }, "expert_rows=8"}};
    all.insert(all.end(), alone.begin(), alone.end());
    return all;
}

/// The names (KernelChoices' fields) of the forms a set of options does not ask for, comma separated: what kernels_off must name so that the run has exactly the forms the set asked for.
std::string forms_not_asked(const q4::VulkanOptions& o) {
    const std::pair<const char*, bool> asked[] = {{"expert_rows", o.expert_rows != 0}, {"dense_rows", o.dense_rows}, {"dense_tokens", o.dense_tokens}, {"shuffle_tree", o.shuffle_tree},
                                                  {"attend_lanes", o.attend_lanes}, {"hazard_barriers", o.hazard_barriers}, {"argmax_split", o.argmax_split}, {"route_rank", o.route_rank},
                                                  {"act_lanes", o.act_lanes}, {"fusion", o.fusion}, {"flush_layers", o.flush_layers != 0}, {"ple_late", o.ple_late}};
    std::string off;
    for (const auto& a : asked)
        if (!a.second) off += std::string(off.empty() ? "" : ",") + a.first;
    return off;
}

void check(VulkanDevice& dev, const std::string& path, const Set& set, const Ids& t, const Read& plain) {
    q4::VulkanOptions o;
    o.expert_card_slots = E;
    o.max_cells = kCells;
    o.prefill_chunk = kRows;
    set.turn_on(o);
    o.kernels_off = forms_not_asked(o);   // only what the set asks for: the device's own defaults must not add to it (#2968; "all" would turn off the form under test too)
    const std::string name = set.name;
    const Read steps = by_tokens(dev, path, o, t);
    const bool in_force = dev.describe_plan().find(set.plan) != std::string::npos;
    // int8 cells and experts on the host's CPU are other arithmetic, not another form: their windows are held to their own tokens
    const bool other_arithmetic = o.kv_int8 || o.expert_card_slots < E;
    if (!other_arithmetic) same(steps, plain, name + ", token by token against the default kernels");
    for (const int kept : {1, 2}) {
        o.rewind_windows = kept;
        const Read w = by_windows(dev, path, o, t);
        same(w, steps, name + (kept == 1 ? ", windows, the state changes places" : ", windows, the state is copied"));
        CHECK_MSG((w.moved > 0) == (kept == 1), "%s: %d windows kept, %llu dispatches wrote the state elsewhere", set.name, kept, (unsigned long long) w.moved);
    }
    std::printf("%s: %s%s\n", set.name, in_force ? "the same bits" : "NOT IN FORCE on this device, so not proven: ", in_force ? "" : dev.describe_plan().c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const bool stq = argc > 1 && std::string(argv[1]) == "stq";
    Env e;
    open_or_skip(e);
    std::printf("device %s\n", e.dev->desc().name.c_str());
    basalt::kernels::cpu::NativeFmt f;
    std::string err;
    CHECK_MSG(stq || basalt::kernels::cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, f, err, 0.0f), "native_fmt: %s", err.c_str());
    synth::TempDir dir;
    Weights w = modelpack::weights_for(f, stq);
    const std::string path = modelpack::write_model(dir.path, w, f, modelpack::Faults{}, "model.basalt");
    std::mt19937 rng(33);
    Ids t((size_t) text_length());
    for (int32_t& x : t) x = (int32_t) (rng() % VOCAB);
    q4::VulkanOptions o;
    o.expert_card_slots = E;
    o.max_cells = kCells;
    o.kernels_off = "all";   // the reference is the plain kernels, whatever the device's table of proven forms says (#2968)
    const Read plain = by_tokens(*e.dev, path, o, t);
    CHECK_MSG(plain.why.empty(), "the text token by token: %s", plain.why.c_str());
    uint64_t sum = 14695981039346656037ull;   // of every score's bytes (FNV-1a): two builds, or two devices, with the same number gave the same bits
    for (const Row& r : plain.rows)
        for (size_t i = 0; i < r.scores.size() * sizeof(float); ++i) sum = (sum ^ reinterpret_cast<const uint8_t*>(r.scores.data())[i]) * 1099511628211ull;
    std::printf("the default kernels' scores of %zu tokens: check sum %016llx\n", plain.rows.size(), (unsigned long long) sum);
    for (const Set& s : sets(stq)) check(*e.dev, path, s, t, plain);
    std::printf("%zu rows of %d scores compared, a text of %d tokens\n", g_rows, VOCAB, text_length());
    return finish(stq ? "window_bits_test stq" : "window_bits_test nvfp4");
}
