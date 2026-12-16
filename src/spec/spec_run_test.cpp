// src/spec/spec_run_test.cpp - the speculative decoding loop and the runner call (2823): a toy target model checks that
// the output never depends on the drafter (none, perfect, always wrong, partly right), the target-pass count, the
// window and KV bookkeeping, the stop rules, the refusals, the drafter choice (auto, off, named) and the result columns.
#include "spec/spec_run.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::spec;

namespace {

int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}
bool has(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

constexpr int kToyVocab = 50;       // the toy model's tokens are 0 .. 49
constexpr int32_t kWrongToken = 99; // never a toy token, so a drafter that says it is always wrong
constexpr int kTapWidth = 2;        // a tap row: the row's token and its position

/// The toy model: the next token depends on the last two tokens of the sequence.
int32_t toy_next(const std::vector<int32_t>& seq) {
    const int64_t a = seq.size() >= 2 ? seq[seq.size() - 2] : 0, b = seq.back();
    return (int32_t) ((a * 31 + b * 17 + 7) % kToyVocab);
}

/// The toy model as a Verifier. It keeps the sequence it has run and treats a window at pos as overwriting everything
/// from pos on, so a window that does not start at the committed length is a bug it reports.
class ToyTarget : public Verifier {
public:
    ToyTarget(int64_t capacity, int taps) : capacity_(capacity), taps_(taps) {}
    int tap_width() const override { return taps_; }
    int64_t capacity() const override { return capacity_; }
    bool verify(const int32_t* tokens, int n, int64_t pos, std::vector<int32_t>& picks, std::vector<float>& taps,
                std::string& err) override {
        ++calls;
        rows += n;
        if (fail_at == calls) { err = "toy target: planned failure"; return false; }
        if (n <= 0 || pos < 0 || pos > (int64_t) seq_.size() || pos + n > capacity_) {
            err = "toy target: window at " + std::to_string(pos) + " of " + std::to_string(n) + " rows is out of range";
            return false;
        }
        seq_.resize((size_t) pos);
        picks.assign((size_t) n, 0);
        taps.assign((size_t) n * (size_t) taps_, 0.0f);
        for (int i = 0; i < n; ++i) {
            seq_.push_back(tokens[i]);
            picks[(size_t) i] = toy_next(seq_);
            if (taps_ >= kTapWidth) {
                taps[(size_t) i * (size_t) taps_] = (float) tokens[i];
                taps[(size_t) i * (size_t) taps_ + 1] = (float) (pos + i);
            }
        }
        return true;
    }
    int calls = 0, fail_at = -1;
    int64_t rows = 0;
private:
    std::vector<int32_t> seq_;
    int64_t capacity_;
    int taps_;
};

enum class Skill { Perfect, Wrong, Half };

/// A drafter for the toy model. It learns the tokens from the taps it is given and refuses a commit that leaves a gap
/// and a draft whose position does not follow its committed rows, so it checks the loop's commits.
class ToyDrafter : public Drafter {
public:
    ToyDrafter(Skill skill, int k) : skill_(skill) {
        decl_.method = "toy";
        decl_.name = "toy-drafter";
        decl_.block_size = k;
        decl_.target.fill(0x42);
    }
    const DrafterDecl& decl() const override { return decl_; }
    int tap_width() const override { return kTapWidth; }
    bool commit(const float* taps, int n_rows, int64_t pos0, std::string& err) override {
        if (++commit_calls_ == fail_commit_at) { err = "toy drafter: planned failure"; return false; }
        if (pos0 < 0 || pos0 > (int64_t) ctx_.size()) { err = "toy drafter: commit leaves a gap"; return false; }
        ctx_.resize((size_t) pos0);
        for (int i = 0; i < n_rows; ++i) {
            if ((int64_t) taps[(size_t) i * kTapWidth + 1] != pos0 + i) { err = "toy drafter: tap position mismatch"; return false; }
            ctx_.push_back((int32_t) taps[(size_t) i * kTapWidth]);
        }
        ++commits;
        return true;
    }
    bool draft(int32_t anchor, int64_t pos, DraftBlock& out, std::string& err) override {
        if (++draft_calls_ == fail_draft_at) { err = "toy drafter: planned failure"; return false; }
        if ((int64_t) ctx_.size() != pos) { err = "toy drafter: committed rows do not end at the anchor"; return false; }
        std::vector<int32_t> seq = ctx_;
        seq.push_back(anchor);
        for (int i = 0; i < decl_.block_size; ++i) {
            int32_t t = toy_next(seq);
            if (skill_ == Skill::Wrong || (skill_ == Skill::Half && i >= 2)) t = kWrongToken;
            out.tokens.push_back(t);
            seq.push_back(t);
        }
        return true;
    }
    int commits = 0;
    int fail_commit_at = -1, fail_draft_at = -1;   // the call (counted from 1) that fails; -1: none
private:
    int commit_calls_ = 0, draft_calls_ = 0;
    DrafterDecl decl_;
    Skill skill_;
    std::vector<int32_t> ctx_;
};

/// The tokens a plain one-token-at-a-time decode of the toy model gives: the definition every run is held to.
std::vector<int32_t> plain_reference(std::vector<int32_t> seq, int max_new, int32_t stop = -1, int64_t capacity = INT32_MAX) {
    std::vector<int32_t> out;
    while ((int) out.size() < max_new) {
        const int32_t t = toy_next(seq);
        out.push_back(t);
        seq.push_back(t);
        if (t == stop) break;
        if ((int64_t) seq.size() > capacity) break;   // the token just made would be the next anchor, with no row left
    }
    return out;
}

GenerateRequest request(std::vector<int32_t> prompt, int max_new, int32_t stop = -1) {
    GenerateRequest r;
    r.prompt = std::move(prompt);
    r.max_new = max_new;
    r.stop_token = stop;
    return r;
}

void test_output_never_depends_on_the_drafter() {
    const std::vector<std::vector<int32_t>> prompts = {{3}, {5, 9, 2}};
    for (const auto& prompt : prompts)
        for (int max_new : {1, 2, 5, 17, 40}) {
            const std::vector<int32_t> want = plain_reference(prompt, max_new);
            const std::string tag = "prompt " + std::to_string(prompt.size()) + " max_new " + std::to_string(max_new);
            for (int mode = 0; mode < 4; ++mode) {
                ToyTarget target(4096, kTapWidth);
                std::unique_ptr<ToyDrafter> d;
                if (mode > 0) d = std::make_unique<ToyDrafter>(mode == 1 ? Skill::Perfect : mode == 2 ? Skill::Wrong : Skill::Half, 4);
                GenerateResult out;
                std::string err;
                const bool ok = generate_greedy(target, d.get(), request(prompt, max_new), out, err);
                const std::string name = tag + " drafter " + (mode == 0 ? "none" : mode == 1 ? "perfect" : mode == 2 ? "wrong" : "half");
                expect(ok, name + ": " + err);
                expect(out.tokens == want, name + ": tokens differ from a plain decode");
                expect(out.stop == StopReason::MaxNew, name + ": stop reason");
                expect(out.stats.accepted <= out.stats.drafted, name + ": more accepted than drafted");
                if (mode == 0) expect(out.stats.drafted == 0 && out.stats.method == "none" && out.stats.k == 0, name + ": stats of a run without a drafter");
                if (mode == 2) expect(out.stats.accepted == 0, name + ": a wrong drafter had drafts accepted");
            }
        }
}

void test_target_passes() {
    const std::vector<int32_t> prompt = {5, 9, 2};
    const int max_new = 41;
    ToyTarget plain(4096, kTapWidth);
    GenerateResult r0;
    std::string err;
    expect(generate_greedy(plain, nullptr, request(prompt, max_new), r0, err), "plain run: " + err);
    expect(r0.target_passes == (uint64_t) max_new - 1 && plain.calls == max_new, "no drafter: one window per token after the prompt window");
    ToyTarget fast(4096, kTapWidth);
    ToyDrafter perfect(Skill::Perfect, 4);
    GenerateResult r1;
    expect(generate_greedy(fast, &perfect, request(prompt, max_new), r1, err), "perfect run: " + err);
    expect(r1.target_passes * 4 < r0.target_passes * 2, "a perfect drafter of 4 cut the target passes by more than half: " +
           std::to_string(r1.target_passes) + " against " + std::to_string(r0.target_passes));
    expect(r1.stats.drafted > 0 && r1.stats.accepted == r1.stats.drafted, "a perfect drafter has every draft accepted");
    expect(r1.stats.method == "toy" && r1.stats.k == 4, "stats name the drafter's method and block size");
    ToyTarget slow(4096, kTapWidth);
    ToyDrafter wrong(Skill::Wrong, 4);
    GenerateResult r2;
    expect(generate_greedy(slow, &wrong, request(prompt, max_new), r2, err), "wrong run: " + err);
    expect(r2.target_passes == r0.target_passes, "an always wrong drafter costs the same passes as none");
    ToyTarget mid(4096, kTapWidth);
    ToyDrafter half(Skill::Half, 4);
    GenerateResult r3;
    expect(generate_greedy(mid, &half, request(prompt, max_new), r3, err), "half run: " + err);
    expect(r3.stats.accepted > 0 && r3.stats.accepted < r3.stats.drafted, "a half-right drafter is accepted in part");
    expect(r3.target_passes < r0.target_passes && r3.target_passes > r1.target_passes, "a half-right drafter lands between");
}

void test_stop_and_capacity() {
    const std::vector<int32_t> prompt = {5, 9, 2};
    const std::vector<int32_t> free_run = plain_reference(prompt, 30);
    const int32_t stop = free_run[10];
    size_t first = 0;
    while (free_run[first] != stop) ++first;
    for (int mode = 0; mode < 2; ++mode) {
        ToyTarget target(4096, kTapWidth);
        ToyDrafter d(Skill::Perfect, 4);
        GenerateResult out;
        std::string err;
        expect(generate_greedy(target, mode ? &d : nullptr, request(prompt, 30, stop), out, err), "stop run: " + err);
        expect(out.stop == StopReason::StopToken, "the stop token ends the run");
        expect(out.tokens == std::vector<int32_t>(free_run.begin(), free_run.begin() + (ptrdiff_t) first + 1),
               "the output ends with the stop token and holds nothing after it");
    }
    for (int mode = 0; mode < 2; ++mode) {
        const int64_t capacity = 14;   // the prompt (3 rows) and the generated tokens' rows fit 14 positions
        ToyTarget target(capacity, kTapWidth);
        ToyDrafter d(Skill::Perfect, 4);
        GenerateResult out;
        std::string err;
        expect(generate_greedy(target, mode ? &d : nullptr, request(prompt, 30), out, err), "capacity run: " + err);
        expect(out.stop == StopReason::Capacity, "a full cache ends the run");
        expect(out.tokens == plain_reference(prompt, 30, -1, capacity), "the tokens up to a full cache equal a plain decode");
    }
}

void test_refusals() {
    ToyTarget target(4096, kTapWidth);
    GenerateResult out;
    std::string err;
    expect(!generate_greedy(target, nullptr, request({}, 4), out, err) && has(err, "prompt"), "an empty prompt is refused");
    err.clear();
    expect(!generate_greedy(target, nullptr, request({1}, 0), out, err) && has(err, "max_new"), "max_new 0 is refused");
    err.clear();
    ToyTarget failing(4096, kTapWidth);
    failing.fail_at = 3;
    expect(!generate_greedy(failing, nullptr, request({1}, 9), out, err) && has(err, "planned failure"), "a target failure is reported");
    err.clear();
    ToyTarget too_small(2, kTapWidth);
    expect(!generate_greedy(too_small, nullptr, request({1, 2, 3}, 4), out, err) && has(err, "prompt"), "a prompt longer than the cache is refused");
    err.clear();
    ToyTarget untapped(4096, 0);
    ToyDrafter d(Skill::Perfect, 4);
    expect(!generate_greedy(untapped, &d, request({1}, 4), out, err) && has(err, "tap"), "a drafter on a target that taps nothing is refused");
    err.clear();
    ToyTarget wide(4096, kTapWidth + 1);
    expect(!generate_greedy(wide, &d, request({1}, 4), out, err) && has(err, "width"), "a drafter and a target of different tap widths are refused");
    for (int phase = 0; phase < 2; ++phase) {   // a drafter that fails mid-run is an error, not a silent fallback
        err.clear();
        ToyTarget target(4096, kTapWidth);
        ToyDrafter failing(Skill::Perfect, 4);
        (phase == 0 ? failing.fail_commit_at : failing.fail_draft_at) = 2;
        expect(!generate_greedy(target, &failing, request({1, 2}, 30), out, err) && has(err, "planned failure"),
               std::string("a drafter failing in ") + (phase == 0 ? "commit" : "draft") + " is an error");
    }
}

DrafterFactory toy_factory(int* made, bool ok = true) {
    return [made, ok](const DrafterDecl& decl, std::string& err) -> std::unique_ptr<Drafter> {
        ++*made;
        if (!ok) { err = "cannot load " + decl.name; return nullptr; }
        return std::make_unique<ToyDrafter>(Skill::Perfect, decl.block_size);
    };
}

DrafterDecl toy_decl(const std::string& name, uint8_t target_fill, int block = 4) {
    DrafterDecl d;
    d.method = "toy";
    d.name = name;
    d.block_size = block;
    d.target.fill(target_fill);
    return d;
}

/// The runner call's fixture: a pack and three drafters found (one tied to it, one tied to another pack, one untied), with
/// a factory that counts the drafters it builds. Each check below starts from a fresh one.
struct RunnerFixture {
    std::vector<int32_t> prompt{5, 9, 2};
    std::vector<int32_t> want = plain_reference(prompt, 20);
    SpecRunConfig cfg;
    int made = 0;
    std::string err;
    SpecRunResult r;

    RunnerFixture() {
        cfg.pack.fill(0x42);
        cfg.found = {toy_decl("other", 0x77), toy_decl("toy-drafter", 0x42), toy_decl("untied", 0)};
        cfg.make_drafter = toy_factory(&made);
    }
    RunnerFixture(const RunnerFixture&) = delete;
    RunnerFixture& operator=(const RunnerFixture&) = delete;

    void auto_off_named() {
    {
        ToyTarget target(4096, kTapWidth);
        expect(run_with_spec(target, cfg, request(prompt, 20), r, err), "auto: " + err);
        expect(made == 1 && r.choice.enabled && r.choice.drafter == "toy-drafter", "auto builds and uses the tied drafter");
        expect(r.gen.tokens == want && r.gen.stats.method == "toy" && r.gen.stats.accepted > 0, "auto: tokens equal a plain decode, drafts accepted");
        expect(has(r.log, "toy-drafter"), "auto logs the drafter it uses");
    }
    {
        made = 0;
        cfg.spec_value = "off";
        ToyTarget target(4096, kTapWidth);
        expect(run_with_spec(target, cfg, request(prompt, 20), r, err), "off: " + err);
        expect(made == 0 && !r.choice.enabled && r.gen.tokens == want && r.gen.stats.method == "none", "off builds no drafter");
        expect(has(r.log, "spec: none") && has(r.log, "off"), "off logs spec: none and why");
    }
    {
        made = 0;
        cfg.spec_value = "toy-drafter";
        ToyTarget target(4096, kTapWidth);
        expect(run_with_spec(target, cfg, request(prompt, 20), r, err), "named: " + err);
        expect(made == 1 && r.gen.stats.method == "toy", "a named drafter is used");
    }
    }

    void duplicate_names() {   // two entries named alike: the factory gets the one tied to this pack
        cfg.found = {toy_decl("toy-drafter", 0x77, 3), toy_decl("toy-drafter", 0x42, 4)};
        int block = 0;
        cfg.make_drafter = [&](const DrafterDecl& d, std::string&) -> std::unique_ptr<Drafter> {
            block = d.block_size;
            return std::make_unique<ToyDrafter>(Skill::Perfect, d.block_size);
        };
        ToyTarget target(4096, kTapWidth);
        expect(run_with_spec(target, cfg, request(prompt, 20), r, err), "duplicate names: " + err);
        expect(block == 4, "the factory got the entry tied to this pack, not the other one of that name");
    }

    void named_refusals() {
    for (const char* bad : {"other", "untied", "absent"}) {
        made = 0;
        cfg.spec_value = bad;
        ToyTarget target(4096, kTapWidth);
        err.clear();
        expect(!run_with_spec(target, cfg, request(prompt, 20), r, err) && !err.empty() && made == 0 && target.calls == 0,
               std::string("named ") + bad + " is an error and nothing runs");
    }
    }

    void auto_without_tied() {
    {
        made = 0;
        cfg.spec_value = "auto";
        cfg.found = {toy_decl("other", 0x77), toy_decl("untied", 0)};
        ToyTarget target(4096, kTapWidth);
        expect(run_with_spec(target, cfg, request(prompt, 20), r, err), "auto with none tied: " + err);
        expect(made == 0 && r.gen.tokens == want && r.gen.stats.method == "none", "auto with no tied drafter runs without one");
        expect(has(r.log, "spec: none"), "auto with no tied drafter logs spec: none");
    }
    }

    void load_failures() {
    {
        made = 0;
        cfg.found = {toy_decl("toy-drafter", 0x42)};
        cfg.make_drafter = toy_factory(&made, false);
        ToyTarget target(4096, kTapWidth);
        expect(run_with_spec(target, cfg, request(prompt, 20), r, err), "auto, drafter fails to load: " + err);
        expect(made == 1 && r.gen.tokens == want && r.gen.stats.method == "none", "auto falls back to no drafter");
        expect(has(r.log, "spec: none") && has(r.log, "cannot load toy-drafter"), "the fallback says why");
        cfg.spec_value = "toy-drafter";
        made = 0;
        ToyTarget again(4096, kTapWidth);
        err.clear();
        expect(!run_with_spec(again, cfg, request(prompt, 20), r, err) && has(err, "cannot load toy-drafter") && again.calls == 0,
               "a named drafter that fails to load is an error and nothing runs");
        made = 0;
        cfg.make_drafter = nullptr;
        cfg.spec_value = "auto";
        ToyTarget no_factory(4096, kTapWidth);
        expect(run_with_spec(no_factory, cfg, request(prompt, 20), r, err) && r.gen.stats.method == "none" && has(r.log, "spec: none"),
               "no way to build a drafter: spec: none");
    }
    }
};

void test_choice_through_the_runner() {
    RunnerFixture().auto_off_named();
    RunnerFixture().duplicate_names();
    RunnerFixture().named_refusals();
    RunnerFixture().auto_without_tied();
    RunnerFixture().load_failures();
}

void test_result_columns() {
    SpecStats none;
    expect(result_header("model,tok_s") == "model,tok_s," + spec_csv_header(), "the header carries the spec columns after the runner's");
    expect(result_row("ergo,0.5", none) == "ergo,0.5,none,0,0", "a run without a drafter ends in none,0,0");
    SpecStats s;
    s.method = "dspark";
    s.k = 8;
    s.drafted = 40;
    s.accepted = 30;
    expect(result_row("ergo,0.5", s) == "ergo,0.5,dspark,8,0.75", "a run with a drafter ends in its method, k and acceptance");
    expect(result_row("", none) == "none,0,0", "an empty base row gives the spec columns alone");
    expect(result_header("") == spec_csv_header(), "an empty base header gives the spec columns alone");
    s.drafted = 3;
    s.accepted = 1;
    expect(result_row("x", s) == "x,dspark,8,0.3333333333333333", "a ratio that does not terminate is written in full");
}

}  // namespace

int main() {
    test_output_never_depends_on_the_drafter();
    test_target_passes();
    test_stop_and_capacity();
    test_refusals();
    test_choice_through_the_runner();
    test_result_columns();
    if (g_fail) {
        std::printf("spec_run_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("spec_run_test: all ok\n");
    return 0;
}
