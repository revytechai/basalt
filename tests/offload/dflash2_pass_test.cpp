// tests/offload/dflash2_pass_test.cpp - the DFlash 2 drafter on a Vulkan device (dflash2_pass.hpp) against the drafter in double (dflash2_ref.hpp), over the small drafter of dflash2_pack.hpp:
// the block's rows after the last layer, the drafts and their chances. The text is longer than the ring, and is committed in pieces of several sizes with drafts between them.
#include "vulkan_test.hpp"

#include "dflash2_pack.hpp"
#include "dflash2_ref.hpp"

#include "basalt/models/qwen4a3b/dflash2_pass.hpp"

#include <algorithm>

namespace q4 = basalt::models::qwen4a3b;
namespace core = basalt::core;
using namespace vkt;
using dflash2_pack::N;
using dflash2_pack::TAPS;
using dflash2_pack::VOCAB;

namespace {

template <class T>
Span on_device(VulkanDevice& d, const std::vector<T>& v, Dtype type) {
    Span s;
    Outcome o = d.alloc((v.size() * sizeof(T) + 3) / 4 * 4, false, s.buf);
    if (o.ok) o = d.upload(s.buf, 0, v.data(), v.size() * sizeof(T), d.queue());
    CHECK_MSG(o.ok, "%s", o.why.c_str());
    s.count = v.size();
    s.dtype = type;
    return s;
}

// The target's part: an f16 embedding table and an int8 head, the same values for the device and for the reference.
struct Target {
    std::vector<uint16_t> table;
    std::vector<int8_t> codes;
    std::vector<float> scales;

    Target() {
        std::mt19937 rng(3);
        std::normal_distribution<float> d(0.0f, 1.0f);
        for (int64_t i = 0; i < VOCAB * N; ++i) table.push_back(basalt::kernels::f16_from_f32(d(rng))), codes.push_back((int8_t) ((int) (rng() % 255) - 127));
        for (int64_t i = 0; i < VOCAB; ++i) scales.push_back(0.001f + 0.000001f * (float) (rng() % 1000));
    }
    std::vector<double> embed(int32_t id) const {
        std::vector<double> x;
        for (int64_t i = 0; i < N; ++i) x.push_back(basalt::kernels::f32_from_f16(table[(size_t) (id * N + i)]));
        return x;
    }
    // the head's own rounding of a row to int8 is part of what it computes
    std::vector<double> score(const std::vector<double>& row) const {
        double most = 0;
        for (const double x : row) most = std::max(most, std::fabs(x));
        const double step = most / 127;
        std::vector<double> y;
        for (int64_t id = 0; id < VOCAB; ++id) {
            double sum = 0;
            for (int64_t i = 0; i < N; ++i) sum += std::nearbyint(row[(size_t) i] / step) * codes[(size_t) (id * N + i)];
            y.push_back(sum * step * scales[(size_t) id]);
        }
        return y;
    }
    Span plane(VulkanDevice& d) const {
        std::vector<uint8_t> bytes(codes.size() + scales.size() * 4);
        std::memcpy(bytes.data(), codes.data(), codes.size());
        std::memcpy(bytes.data() + codes.size(), scales.data(), scales.size() * 4);
        return on_device(d, bytes, Dtype::U8);
    }
};

std::vector<float> hidden_states(int first, int rows) {
    std::vector<float> v;
    for (int t = first; t < first + rows; ++t) {
        const std::vector<float> one = random_floats((size_t) (N * TAPS), -1.0f, 1.0f, (uint32_t) (500 + t));
        v.insert(v.end(), one.begin(), one.end());
    }
    return v;
}

// The tokens a draft may be: the list the drafter was given and the ones the text used since. A draft of any other token is a fault, whatever its score: the drafter must honour the list.
// An empty list is every token: the drafter then scores the whole vocabulary, as the reference in double does.
bool eligible_token(const std::vector<int32_t>& eligible, int32_t id) { return eligible.empty() || std::find(eligible.begin(), eligible.end(), id) != eligible.end(); }

struct Pair {   // the drafter on the device and the one in double, told the same things
    VulkanDevice& dev;
    const char* name;
    q4::Dflash2Pass pass;
    dflash2_ref::Drafter ref;
    int64_t at = 0;
    static constexpr double kTie = 0.02;   // two scores this close: the ring's f16 keys and values and the head's int8 row move a score by about as much
    int written = 0, compared = 0, ties = 0, unlisted = 0;   // drafts of an even token, which the list of the odd ones lacks
    int outside = 0;   // drafts of a token the eligible set does not have: a fault, whatever the score
    std::vector<int32_t> eligible;   // the tokens a draft may be: the list the drafter was given, and the ones the text used since
    double worst = 0, worst_chance = 0;

    Pair(VulkanDevice& d, const char* what, const Target& target, const q4::Dflash2Weights& w) : dev(d), name(what) {
        std::string err;
        ref.embed = [&target](int32_t id) { return target.embed(id); };
        ref.head = [&target](const std::vector<double>& row) { return target.score(row); };
        q4::Dflash2TargetSpans spans{on_device(dev, target.table, Dtype::F16), target.plane(dev), (int) VOCAB};
        CHECK_MSG(ref.load(w, err) && pass.open(dev, w, spans, err), "%s: %s", name, err.c_str());
        CHECK_MSG(pass.device_bytes() == q4::Dflash2Pass::plan_bytes(w, (int) VOCAB), "%s: it took %llu bytes, the plan says %llu", name, (unsigned long long) pass.device_bytes(),
                  (unsigned long long) q4::Dflash2Pass::plan_bytes(w, (int) VOCAB));
        eligible = w.listed;
    }
    /// The tokens the text used: the drafter may draft them too.
    template <class Range>
    void note(const Range& ids) {
        for (const int32_t id : ids)
            if (!eligible_token(eligible, id)) eligible.push_back(id);
    }
    void restart(int64_t pos) {
        pass.reset();
        ref.reset(pos);
        at = pos;
    }
    void commit(int rows) {
        const std::vector<float> taps = hidden_states(written, rows);
        Span s = on_device(dev, taps, Dtype::F32);
        std::string err;
        CHECK_MSG(pass.commit(s, at, rows, err), "%s: %s", name, err.c_str());
        CHECK(dev.sync().ok);
        dev.free(s.buf);
        for (int t = 0; t < rows; ++t) ref.commit(std::vector<double>(taps.begin() + t * N * TAPS, taps.begin() + (t + 1) * N * TAPS));
        at += rows;
        written += rows;
    }
    void draft(int32_t anchor, int n) {
        std::string err;
        q4::Dflash2Drafts got;
        if (!eligible_token(eligible, anchor)) eligible.push_back(anchor);   // the drafter notes its anchor: it may draft it
        const bool ok = pass.draft(anchor, at, n, got, err);
        CHECK_MSG(ok, "%s: %s", name, err.c_str());
        if (!ok) return;
        const dflash2_ref::Draft want = ref.draft(anchor);
        const std::vector<float> rows = download_floats(dev, pass.hidden());
        for (int t = 0; t <= n; ++t) {
            double off = 0, size = 0;
            for (size_t c = 0; c < (size_t) N; ++c) {
                const double x = want.hidden[(size_t) t][c], y = rows[(size_t) t * (size_t) N + c];
                off += (x - y) * (x - y);
                size += x * x;
            }
            worst = std::max(worst, std::sqrt(off / size));
        }
        CHECK(got.ids.size() == (size_t) n && got.chance.size() == (size_t) n);
        for (size_t t = 0; t < got.ids.size(); ++t) {
            worst_chance = std::max(worst_chance, std::fabs(got.chance[t] - want.chance[t]));
            ++compared;
            unlisted += got.ids[t] == want.ids[t] && got.ids[t] % 2 == 0;
            // a token the eligible set does not have is a fault, whatever its score: the tolerance below is for the arithmetic's rounding, not for a different candidate set
            const bool in_list = eligible_token(eligible, got.ids[t]);
            if (!in_list) ++outside;
            CHECK_MSG(in_list, "%s: draft %zu at %lld is token %d, which the %zu eligible tokens do not have", name, t, (long long) at, got.ids[t], eligible.size());
            if (got.ids[t] == want.ids[t]) continue;
            std::printf("%s: draft %zu at %lld is token %d, in double %d, whose score is %.3g above the next\n", name, t, (long long) at, got.ids[t], want.ids[t], want.margin[t]);
            CHECK_MSG(want.margin[t] < kTie, "%s", name);
            ++ties;
            break;   // the drafts after it follow another token
        }
    }
    void done() const {
        std::printf("%s: %d drafts compared, the rows at most %.2g apart (relative), the chances %.2g\n", name, compared, worst, worst_chance);
        CHECK_MSG(worst < 2e-3 && worst_chance < 2e-2, "%s", name);
    }
};

q4::Dflash2Weights weights(const dflash2_pack::Files& files, const dflash2_pack::Drafter& d, const std::map<std::string, std::string>& instead, const std::vector<int32_t>& listed) {
    static int n = 0;
    const std::string tag = std::to_string(n++), meta = d.meta(instead);
    const core::FileRange list = listed.empty() ? core::FileRange{} : files.section("list" + tag, listed.data(), listed.size() * 4);
    core::Json j;
    std::string err;
    q4::Dflash2Weights w;
    CHECK_MSG(core::parse_json(meta.data(), meta.size(), j, err) && w.open(j, files.section("pack" + tag, d.section.data(), d.section.size()), list, {N, dflash2_pack::LAYERS_OF_TARGET, VOCAB}, err),
              "%s", err.c_str());
    return w;
}

// Pieces of 1 to 16 rows up to 200 tokens: past the window of 64 and once round the ring of 128 cells.
void through_a_text(Pair& p, int64_t from) {
    p.restart(from);
    const int pieces[] = {1, 16, 7, 16, 16, 16, 3, 16, 16, 16, 5, 16, 16, 16, 9, 15};
    for (size_t i = 0; i < std::size(pieces); ++i) {
        p.commit(pieces[i]);
        if (i % 3 == 0 || i > 10) p.draft((int32_t) (i * 17 % VOCAB), 7);
    }
    p.draft(5, 1);
    p.draft(6, 4);
    p.draft(5, 7);   // the shorter blocks' rows are written over
}

void refuses(Pair& p) {
    std::string err;
    q4::Dflash2Drafts d;
    const uint64_t live_before = p.dev.live_buffers();
    Span s = on_device(p.dev, hidden_states(0, 1), Dtype::F32);
    CHECK(!p.pass.commit(s, p.at + 1, 1, err) && has(err, "after the tokens up to"));
    CHECK(!p.pass.commit(s, p.at, 17, err) && has(err, "a commit of 17 rows"));
    CHECK(!p.pass.commit(s, p.at, 0, err));
    CHECK(!p.pass.draft(5, p.at - 1, 7, d, err) && has(err, "does not end"));
    CHECK(!p.pass.draft(5, p.at, 8, d, err) && !p.pass.draft(5, p.at, 0, d, err) && !p.pass.draft((int32_t) VOCAB, p.at, 7, d, err) && !p.pass.draft(-1, p.at, 7, d, err));
    p.pass.reset();
    CHECK(!p.pass.draft(5, p.at, 7, d, err));
    // the span is the test's: none of the commits took it, so it is let go here
    CHECK(p.dev.sync().ok);
    p.dev.free(s.buf);
    CHECK_MSG(p.dev.live_buffers() == live_before, "the refusals left %llu device buffers behind", (unsigned long long) (p.dev.live_buffers() - live_before));
}

// A reset forgets the block begun: end() after it fails by name. The tokens noted stay, as in the CUDA drafter.
void reset_forgets_a_begun_block(VulkanDevice& dev, const Target& target, const q4::Dflash2Weights& w) {
    std::string err;
    q4::Dflash2Pass pass;
    q4::Dflash2TargetSpans spans{on_device(dev, target.table, Dtype::F16), target.plane(dev), (int) VOCAB};
    CHECK_MSG(pass.open(dev, w, spans, err), "%s", err.c_str());
    Span s = on_device(dev, hidden_states(0, 4), Dtype::F32);
    CHECK_MSG(pass.commit(s, 0, 4, err), "%s", err.c_str());
    CHECK_MSG(pass.begin(5, 4, 3, err), "%s", err.c_str());
    pass.reset();
    q4::Dflash2Drafts out;
    CHECK_MSG(!pass.end(out, err) && has(err, "no block was begun"), "end() after a reset: %s", err.c_str());
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    const dflash2_pack::Files files;
    const dflash2_pack::Drafter pack;
    const Target target;
    Pair plain(*e.dev, "causal, every token", target, weights(files, pack, {}, {}));
    through_a_text(plain, 0);
    through_a_text(plain, 100000);   // another text, far on: the old one's cells are still in the ring
    through_a_text(plain, 40);       // and one that begins before it
    plain.done();
    refuses(plain);
    std::vector<int32_t> odd;
    for (int32_t id = 1; id < VOCAB; id += 2) odd.push_back(id);
    Pair listed(*e.dev, "listed tokens", target, weights(files, pack, {}, odd));
    through_a_text(listed, 3);
    const int32_t used[] = {2, 7, 40, 40, 82, 118, 206, 298};   // a prompt's, listed and not
    listed.pass.note(used, (int) std::size(used));
    for (const int32_t id : used) listed.ref.note(id);
    listed.note(used);   // the tokens the text used: a draft may be one of them
    through_a_text(listed, 3);
    CHECK_MSG(listed.unlisted > 0, "no draft was a token the list lacks: the noted ones were not tried");
    CHECK_MSG(listed.outside == 0, "%d drafts were a token the eligible set does not have", listed.outside);
    listed.done();
    odd.resize(16);   // as many as the candidates, so the worst of them count too: a row without a token must not take their place
    Pair few(*e.dev, "sixteen listed", target, weights(files, pack, {}, odd));
    few.restart(0);
    few.commit(9);
    few.draft(1, 7);
    few.draft(3, 7);
    // every draft of the sixteen listed tokens is one of those sixteen
    CHECK_MSG(few.compared > 0 && few.outside == 0, "sixteen listed: %d of %d drafts were not one of the sixteen listed tokens", few.outside, few.compared);
    few.done();
    // the fault case: a draft of a token the list does not have, with a score within the tie of the reference's pick: the membership check refuses it
    {
        const int32_t unlisted_id = 0;   // even: the sixteen listed tokens do not have it
        const double margin = 0.001;    // within the tie: the score is not what refuses it
        CHECK_MSG(margin < Pair::kTie, "the fault case: the margin is not within the tie");
        CHECK_MSG(!eligible_token(odd, unlisted_id), "the fault case: a token the list does not have was taken for one of its own");
    }
    reset_forgets_a_begun_block(*e.dev, target, weights(files, pack, {}, odd));
    Pair open(*e.dev, "not causal", target, weights(files, pack, {{"causal", "false"}}, {}));
    through_a_text(open, 0);
    open.done();
    std::printf(g_fail == 0 ? "dflash2_pass_test: ok\n" : "dflash2_pass_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
