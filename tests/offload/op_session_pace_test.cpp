// tests/offload/op_session_pace_test.cpp - how fast a text comes with a model's own drafter and without, CALCULATED for a device whose times are given: the session (model/op_session.hpp) with its rule for
// rounds without drafts (draft_pace.hpp), under the server's rounds for one slot and its choice of the window (spec/draft_policy.hpp). No device, no pack, no clock but the test's own.
//
// The times are a GB10's on Vulkan as measured by 2026-12-23 (Qwen4-35B-A3B), for two sets of kernels: a window of 1, 2, 4 and 8 rows, the rows between on the straight line; taking wrong drafts back. The drafter's own
// 10.5 ms a block, 1 ms to read what was kept and 0.05 ms to keep a row are estimates. The drafts of the prose are the real drafter's on 244 positions of a greedy reply: the chances it stated and how many of its 7 were right.
//   * a drafter that does not pay costs little: the bounds below, for a short reply and a long one, whatever chances it states;
//   * drafts that are right take the wide window and give the speed;
//   * --reproducible: no clock, the same rounds on every run.
#include "basalt/backend/op_drafter.hpp"
#include "basalt/backend/op_model.hpp"
#include "basalt/model/op_session.hpp"
#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace bk = basalt::backend;
namespace md = basalt::model;
using Ids = std::vector<int32_t>;

namespace {

int g_fail = 0;
#define CHECK_MSG(c, ...)                                                                  \
    do {                                                                                   \
        if (!(c)) { std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } \
    } while (0)

constexpr int kVocab = 64, kBlock = 7;
// the bounds: the least of the speed without a drafter that a server with one gives, whatever it drafts
constexpr double kLeastShort = 0.85, kLeastLong = 0.95;   // a reply of 256 tokens as the first of the server's life, one of 4000

double g_ms = 0;   // the clock

double between(const std::map<int, double>& at, int x) {
    const auto hi = at.lower_bound(x);
    if (hi->first == x) return hi->second;
    const auto lo = std::prev(hi);
    return lo->second + (hi->second - lo->second) * (x - lo->first) / (hi->first - lo->first);
}
struct Kernels { const char* name; std::map<int, double> window; };
const Kernels kKernels[] = {{"the default kernels, which the program starts with", {{1, 46.3}, {2, 54.9}, {4, 76.7}, {8, 135.3}}}, {"all optional kernels on, as model_run can", {{1, 34.9}, {2, 46.6}, {4, 65.4}, {8, 113.0}}}};
const Kernels* g_kernels = &kKernels[0];
double window_ms(int rows) { return between(g_kernels->window, rows); }
double replay_ms(int kept) { return between({{0, 0.0}, {1, 1.11}, {3, 1.56}, {5, 2.10}, {7, 2.68}}, kept); }   // the measured taking back less its copy, which the state swap leaves out
constexpr double kCommitMs = 1.0, kCopyMs = 0.05;
double g_block_ms = 10.5;   // or the first argument, to see what another drafter's time gives

int32_t text(int64_t pos) { return (int32_t) ((pos * 7919 + pos / 3) % kVocab); }

struct Model final : bk::OpModel {
    bk::OpDrafter* own = nullptr;
    int pos = 0;
    long wrong_input = 0;
    int most = 16;                 // max_rows()
    double row_ms = 0;             // above 0: a pass takes this for each of its rows
    std::vector<int> passes;       // the rows of every step_batch
    bk::Device& device() override { std::abort(); }
    bk::OpDrafter* drafter() override { return own; }
    bool step(int token, std::vector<float>*, int& greedy, std::string&) override {
        wrong_input += token != text(pos);
        g_ms += window_ms(1);
        greedy = text(++pos);
        return true;
    }
    bool step_batch(const int32_t* t, int n, bk::HeadRows, std::vector<float>*, std::vector<int>* greedy, std::string&) override {
        wrong_input += t[0] != text(pos);
        g_ms += row_ms > 0 ? row_ms * n : window_ms(n);
        passes.push_back(n);
        if (greedy != nullptr) greedy->clear();
        for (int i = 0; i < n; ++i, ++pos)
            if (greedy != nullptr) greedy->push_back(text(pos + 1));
        last_ = n;
        return true;
    }
    int max_rows() const override { return most; }
    int draft_rows() const override { return 16; }
    bool keeps_row_logits() const override { return true; }
    bool reset(std::string&) override { pos = 0; return true; }
    bool rewind_to(int p, std::string&) override {
        if (p < pos - last_) return false;   // only the last window can be taken back
        g_ms += replay_ms(last_ - (pos - p));
        pos = p;
        return true;
    }
    int position() const override { return pos; }
    int capacity() const override { return 1 << 20; }
    int vocab() const override { return kVocab; }
    std::string startup() const override { return ""; }

private:
    int last_ = 0;
};

struct Round { int right = 0; float chance[kBlock] = {}; };
using Drafts = std::function<Round(int64_t pos)>;

struct Drafter final : bk::OpDrafter {
    Drafts of;
    long blocks = 0;
    int block() const override { return kBlock; }
    int min_context() const override { return 0; }
    bool reset(std::string&) override { return true; }
    bool commit(int64_t, int rows, std::string&) override {   // Dflash2Pass's way: the rows wait until there are 16 of them or a block needs them
        if (waiting_ + rows > 16) read();
        waiting_ += rows;
        g_ms += kCopyMs;
        return true;
    }
    bool begin(int32_t, int64_t pos, int, std::string&) override {
        read();
        ++blocks;
        at_ = pos;
        g_ms += g_block_ms;
        return true;
    }
    bool end(int32_t* ids, float* chance, int& n, std::string&) override {
        const Round r = of(at_);
        for (int i = 0; i < n; ++i) {
            ids[i] = i < r.right ? text(at_ + 1 + i) : (text(at_ + 1 + i) + 1) % kVocab;
            chance[i] = r.chance[i];
        }
        return true;
    }

private:
    void read() { g_ms += waiting_ > 0 ? kCommitMs : 0.0, waiting_ = 0; }
    int64_t at_ = 0;
    int waiting_ = 0;
};

struct Reply { double tok_s = 0; long blocks = 0; int window[9] = {}; };

// a greedy reply of `n` tokens as the server runs one slot: the window its policy chooses among the drafts, then the drafts for the next, the policy told what the round took
Reply reply(const Drafts& of, int n, bool timed = true) {
    Model m;
    Drafter d;
    d.of = of;
    if (of) m.own = &d;
    md::OpSession s(m, "test");
    s.set_window_rows(8);
    s.set_timed_drafts(timed, [] { return g_ms; });
    basalt::spec::DraftPolicy sizes(8, 0.03, timed, 0.0);
    Reply r;
    int32_t ids[kBlock] = {};
    float chance[kBlock] = {};
    int drafts = 0;
    int64_t pos = 0;
    const double start = g_ms;
    while (pos < n) {
        const double t0 = g_ms;
        const int T = drafts > 0 ? sizes.window(chance, drafts) : 1;
        Ids window{text(pos)}, picks((size_t) T, -1);
        window.insert(window.end(), ids, ids + (T - 1));
        md::DecodeRequest q;
        q.tokens = window.data();
        q.n_tokens = T;
        q.pos = pos;
        (T > 1 ? q.row_tokens : q.next_token) = picks.data();
        const md::Result ran = s.decode_window(q);
        CHECK_MSG(ran.ok(), "%s", ran.message.c_str());
        if (!ran.ok()) break;
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == picks[(size_t) a]) ++a;
        ++r.window[T];
        const std::vector<float> stated(chance, chance + (T - 1));
        pos += a + 1;
        drafts = 0;
        const md::Result b = s.draft_begin(picks[(size_t) a], pos, kBlock);
        CHECK_MSG(b.ok() || b.status == md::Status::NotImplemented, "%s", b.message.c_str());
        if (b.ok()) (void) s.draft_end(ids, chance, kBlock, drafts, {});
        sizes.observe_window(stated.data(), T, a, g_ms - t0);
    }
    CHECK_MSG(m.wrong_input == 0, "%ld windows did not begin with the text's token", m.wrong_input);
    r.tok_s = 1000.0 * (double) pos / (g_ms - start);
    r.blocks = d.blocks;
    return r;
}

// the prose: a digit for the right drafts, then the 7 chances in hundredths
const char* const kProse =
    "041854599995228 087964659739645 285409950525892 186714244412777 073366657607286 039538247965345 036617059569638 198559699806366 083989881636697 160607099286839 399999266976177 299755097447637 "
    "190446167448739 050435181644097 066356499764085 041657398997261 077988096997653 197729699754759 066989956605169 470917399599733 357849964784296 299994088306055 199425640233738 067534046958775 "
    "399758338349683 294956245584856 069588551676248 052996289406969 099347836942354 054954156823046 063999576324643 041898042389746 599999999995655 499999999525296 399999857689860 299987497996675 "
    "199659799777232 042989999423948 495979998554940 390999968748131 299995972456648 199729544496843 071893551715689 596744964775799 199384471549964 399998253925153 299924596337578 189429554767754 "
    "036983925317450 398514978364244 045778591813448 194679093999752 452909995297996 394997861527198 299977246826960 156615883756753 099646750484448 179614674555957 272996485652765 199288354296062 "
    "061217145304854 028756844435328 199359985344086 027999321866282 299572630857682 399939676999299 279897099849956 198809999993080 083999999338757 386869985999998 495999999307441 399999935242955 "
    "299994734336076 199504149547966 042454087313361 197249264334428 184407876452890 298542857764922 028846241278972 247927054749646 199906470955643 089486699279392 028783373312362 156413923745332 "
    "042603052889053 177272851545540 056294762783760 155198769546128 062977934433859 198398561573644 039425367625649 050996080366596 299598555979774 581569999876268 495999991634882 399999458507746 "
    "499894886698770 392608871877033 244904886382765 178434919838657 178663588823339 296984470544093 199867766438989 030504247929436 387947950933799 299944494419940 182659135234446 080853663433640 "
    "050988697674032 294993650564046 199515559515171 152857929687283 061624176624239 799768737999997 764904999999889 694639999998484 599999999965125 499999996473998 399999743528942 299973843905098 "
    "199307370489930 023527978329846 196749499383291 450999836483730 299995535629222 199714245367126 051374830573078 155292555278338 081484967744740 022909122993956 196502864477855 155313087672668 "
    "090349475998560 069677243538361 799907699999958 699779998986825 679999997784958 499999988608138 499999574816850 399948190494061 293927950366162 191504724598263 041859454509961 061305726997740 "
    "185467455863947 028566432965889 399654256606551 276675960673945 172145879605566 023894747344584 299374126558144 199763667409948 052496529444945 686939999997985 699999999887644 599999968857448 "
    "499998984576039 399947759473543 298815451432878 399859960455265 293995948497186 187508352845028 060862136664690 018255783453290 182605065476487 029789952896373 086912026889366 195569957879196 "
    "186726181939999 033889363989963 799999599999195 799989998859399 794999989939999 799999298999999 699969799999988 599999999999446 499999999429041 399999948804671 299996275506933 199646925803127 "
    "069562480422556 499465582562649 484917452945792 657928599989930 571949996992675 653999999253543 599999970513439 399998838676527 299884369662827 184517953636042 150493288863657 042958549503742 "
    "393944065372724 297704457258098 199319576402842 079942383439050 193269450935846 095925486514875 258995388673956 198529166385551 148444032736343 262712556493736 160329446343425 044309143532833 "
    "299483486783837 169284494377149 072673667259369 020819568427984 299594324536149 053205552845062 020457631517936 376928845478172 299902648614261 197399572558138 058934264704165 258653354509680 "
    "041604637954287 147703799789735 065389920673486 182386491533778 063796145304478 199539468466235 083897535998798 196743199929284 082303943978130 092608569504571 290743696464651 185459437387973 "
    "052943499697170 199726244495429 026804524384233 068764033253548 079589932567153 039622283358028 271684395733821 182259472392294 064997323436777 085733593483856 499999994583592 399999854359166 "
    "299995038935837 199634490603988 067458948468745 199874648894341 ";

std::vector<Round> prose() {
    std::vector<Round> v;
    for (const char* p = kProse; *p != '\0'; p += 2 * kBlock + 2) {
        Round r;
        r.right = p[0] - '0';
        for (int i = 0; i < kBlock; ++i) r.chance[i] = 0.01f * (float) ((p[1 + 2 * i] - '0') * 10 + p[2 + 2 * i] - '0');
        v.push_back(r);
    }
    return v;
}

Round stated(int right, float chance) {
    Round r;
    r.right = right;
    std::fill_n(r.chance, kBlock, chance);
    return r;
}

struct Case { const char* name; Drafts drafts; bool mostly_right = false; double least = kLeastLong; };   // least: of a long reply's speed against none

// every case with one kernel set's windows; the bounds hold for the drafter's estimated time, `bounds` false only shows the numbers
void calculate(const Kernels& kernels, const std::vector<Case>& cases, bool bounds) {
    g_kernels = &kernels;
    const double plain = reply({}, 4000).tok_s;
    std::printf("calculated for %s, with a drafter of %.1f ms a block (an estimate); without a drafter: %.1f tok/s\n", kernels.name, g_block_ms, plain);
    for (const Case& c : cases) {
        const Reply s = reply(c.drafts, 256), l = reply(c.drafts, 4000);
        const int most = (int) (std::max_element(l.window + 1, l.window + 9) - l.window);
        std::printf("  %-34s 256 tokens %5.1f tok/s %.3fx, 4000 tokens %5.1f tok/s %.3fx, %ld blocks, most windows of %d rows\n", c.name, s.tok_s, s.tok_s / plain, l.tok_s, l.tok_s / plain, l.blocks, most);
        if (!bounds) continue;
        CHECK_MSG(s.tok_s >= kLeastShort * plain, "%s: a short reply at %.3f of the speed without a drafter", c.name, s.tok_s / plain);
        CHECK_MSG(l.tok_s >= c.least * plain, "%s: a long reply at %.3f of the speed without a drafter", c.name, l.tok_s / plain);
        if (c.mostly_right) CHECK_MSG(most == 8 && l.tok_s > 1.9 * plain, "%s: windows of %d rows, %.2fx", c.name, most, l.tok_s / plain);
    }
}

// Texts between those that pay and those that do not are the hard ones: a rule that judges by few rounds takes luck for speed there. The prose's drafts, each right one kept with chance `keep`,
// over many sequences of luck: the least and the mean of the speed against none, for a long reply and for the first 256 tokens.
void spread(const Kernels& kernels, const std::vector<Round>& real, bool bounds) {
    constexpr int kSeeds = 24;
    g_kernels = &kernels;
    const double plain = reply({}, 4000).tok_s;
    std::printf("calculated for %s, %d sequences each:\n", kernels.name, kSeeds);
    for (const double keep : {0.5, 0.6, 0.7, 0.75, 0.8, 0.9}) {
        double sum = 0, least = 9, short_least = 9;
        for (int seed = 0; seed < kSeeds; ++seed) {
            std::mt19937 rng((uint32_t) (100 + seed));
            std::uniform_real_distribution<double> u(0.0, 1.0);
            const Drafts d = [&](int64_t pos) {
                Round r = real[(size_t) pos % real.size()];
                int kept = 0;
                while (kept < r.right && u(rng) < keep) ++kept;
                r.right = kept;
                return r;
            };
            const double x = reply(d, 4000).tok_s / plain;
            sum += x, least = std::min(least, x), short_least = std::min(short_least, reply(d, 256).tok_s / plain);
        }
        std::printf("  a right draft kept %2.0f%%: mean %.3fx, least %.3fx, least over the first 256 tokens %.3fx\n", 100 * keep, sum / kSeeds, least, short_least);
        if (bounds) CHECK_MSG(least >= kLeastLong && short_least >= kLeastShort, "a right draft kept %.2f: %.3fx, %.3fx", keep, least, short_least);
    }
}

// 3000 tokens whose drafts are never right, by when the drafter rests for its longest stretches, and then text whose drafts are: the drafter comes back, and the whole is faster than without
void changes(const Kernels& kernels, bool bounds) {
    g_kernels = &kernels;
    const Drafts d = [](int64_t pos) { return stated(pos < 3000 ? 0 : kBlock, 0.97f); };
    const double plain = reply({}, 6000).tok_s, first = reply(d, 3000).tok_s, whole = reply(d, 6000).tok_s;
    const double second = 3000.0 / (6000.0 / whole - 3000.0 / first);
    std::printf("calculated for %s: 3000 tokens never right %.3fx, the 3000 after them, always right, %.2fx\n", kernels.name, first / plain, second / plain);
    if (bounds) CHECK_MSG(second > 1.6 * plain, "the drafter came back late: %.2fx", second / plain);
}

/// The passes over a prompt of `tokens` on a device that takes `row_ms` a row, read by a session of its own, `prompts` times one after the other.
std::vector<int> prompt_passes(double row_ms, int most, int tokens, bool timed = true, int prompts = 1) {
    Model m;
    m.most = most, m.row_ms = row_ms;
    md::OpSession s(m, "test");
    s.set_timed_drafts(timed, [] { return g_ms; });
    Ids ids;
    for (int i = 0; i < tokens; ++i) ids.push_back(text(i));
    for (int i = 0; i < prompts; ++i) {
        md::PrefillRequest r;
        r.tokens = ids.data(), r.n_tokens = tokens, r.pos = 0;
        const auto done = s.prefill_chunk(r);
        CHECK_MSG(done.ok() && m.pos == tokens && m.wrong_input == 0, "%g ms a row: the prompt is not read: %s", row_ms, done.message.c_str());
    }
    return m.passes;
}

// a prompt's passes follow the device's speed: long on a fast one, never longer than the wait for a pass on a slow one
void passes() {
    const Ids fast = prompt_passes(1.6, 512, 4000);   // a GB10 with every kernel: 512 rows in 0.8 s
    CHECK_MSG((fast == Ids{16, 32, 64, 128, 256, 512, 512, 512, 512, 512, 512, 432}), "a fast device: %zu passes, the longest %d", fast.size(), *std::max_element(fast.begin(), fast.end()));
    const Ids again = prompt_passes(1.6, 512, 1024, true, 2);   // what was learned stays
    CHECK_MSG(again.size() > 2 && again[again.size() - 1] == 512 && again[again.size() - 2] == 512, "a second prompt does not begin with long passes");
    for (const double row_ms : {20.0, 100.0, 300.0, 900.0}) {
        const Ids slow = prompt_passes(row_ms, 512, 600);
        const int longest = *std::max_element(slow.begin() + 1, slow.end());
        std::printf("%g ms a row: %zu passes, the longest after the first %d rows, %.1f s\n", row_ms, slow.size(), longest, longest * row_ms / 1000);
        CHECK_MSG(longest * row_ms <= 2 * md::OpSession::kPassLongMs, "%g ms a row: a pass of %d rows takes %.1f s", row_ms, longest, longest * row_ms / 1000);
        CHECK_MSG(slow.back() * row_ms <= md::OpSession::kPassLongMs, "%g ms a row: the passes end at %.1f s", row_ms, slow.back() * row_ms / 1000);
    }
    CHECK_MSG((prompt_passes(1.6, 512, 1100, false) == Ids{512, 512, 76}), "without the clock the passes are not the model's most");
    CHECK_MSG((prompt_passes(1.6, 16, 40) == Ids{16, 16, 8}), "a model of 16 rows");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_block_ms = std::atof(argv[1]);
    const std::vector<Round> real = prose();
    CHECK_MSG(real.size() == 244, "the prose has %zu positions", real.size());
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const auto recorded = [&](int64_t pos) { return real[(size_t) pos % real.size()]; };
    // a sampled reply of the same text: a draft is right only when the draw falls on it too, so fewer are, and the stated chances do not say so
    const auto sampled = [&](int64_t pos) {
        Round r = recorded(pos);
        int kept = 0;
        while (kept < r.right && u(rng) < 0.75) ++kept;
        r.right = kept;
        return r;
    };
    const auto right = [&](int64_t) {
        int n = 0;
        while (n < kBlock && u(rng) < 0.97) ++n;
        return stated(n, 0.97f);
    };
    const std::vector<Case> cases = {{"prose, greedy, as recorded", recorded, false, 1.15}, {"prose, sampled", sampled}, {"never right, and says so", [](int64_t) { return stated(0, 0.05f); }},
                                     {"never right, chance stated 0.97", [](int64_t) { return stated(0, 0.97f); }}, {"never right, the prose's chances", [&](int64_t p) { Round r = recorded(p); r.right = 0; return r; }},
                                     {"structured text, 97% right", right, true}};
    for (const Kernels& k : kKernels) spread(k, real, argc < 2), changes(k, argc < 2);
    for (const Kernels& k : kKernels) calculate(k, cases, argc < 2);
    if (argc > 1) return 0;
    passes();
    // without the clock every round drafts, and the same rounds come again
    const Reply a = reply(cases[2].drafts, 256, false), b = reply(cases[2].drafts, 256, false);
    CHECK_MSG(a.blocks == b.blocks && a.blocks >= 250 && std::equal(a.window, a.window + 9, b.window), "%ld and %ld blocks", a.blocks, b.blocks);
    std::printf(g_fail == 0 ? "op_session_pace_test: ok\n" : "op_session_pace_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
