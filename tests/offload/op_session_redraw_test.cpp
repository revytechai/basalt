// tests/offload/op_session_redraw_test.cpp - the row drawn again under a grammar mask or under a script's bias (model/op_session.cpp): the row's own draw is not the refused one's.
//
// The model is a fake one with fixed logits: three tokens whose softmax over the top_k list of three is (0.40, 0.35, 0.25), so a row's pick is a known
// function of the row's draw number. The session is driven as generate drives it: one token a window, the counter a window further on every time, and
// every window's row drawn again under a mask, under a bias and under both.
//
// Checked: the shares of the two tokens a mask leaves (0.35/0.60 and 0.25/0.60), the same under a bias and under both; the exact pick of the rows
// against the counter rule written out here (a mask flips bit 63 of the counter, a bias alone bit 62) with the Philox stream worked out here; a redraw
// with neither mask nor bias the row's own pick, bit for bit; and a second redraw of the same row the same token, as the device sessions do (the
// counter of a redraw is the row's own number with the bit of the mask or of the bias, every time).
#include "basalt/backend/op_model.hpp"
#include "basalt/model/op_session.hpp"
#include "fake_backend.hpp"
#include "philox_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace bk = basalt::backend;
namespace md = basalt::model;

namespace {

int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECK_MSG(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

constexpr int kVocab = 3;
constexpr uint64_t kSeed = 20261229;
constexpr int kRows = 4000;                 // the rows the shares are counted over
constexpr int kPrint = 4;                   // the lines a check prints before it stops
constexpr double kP0 = 0.40, kP1 = 0.35, kP2 = 0.25;   // the softmax over the list of three
constexpr double kShare1 = kP1 / (kP1 + kP2);           // 0.583333: the share of the token a mask leaves first
constexpr double kOnBoundary = 1e-5;                   // how near a cumulative a draw may sit and the test does not say
constexpr double kSigmaLimit = 4.0;                    // the rule's share may sit this many standard errors from the expected one
constexpr uint64_t kMaskBit = 1ull << 63;              // the rule, written out here: a mask flips bit 63
constexpr uint64_t kBiasBit = 1ull << 62;              // and a bias alone bit 62
const uint32_t kMaskBanTop[1] = {0xFFFFFFFEu};         // token 0 is out, the others in
const std::vector<float> kBiasBanTop = {std::numeric_limits<float>::lowest(), 0.0f, 0.0f};   // the same ban, as a bias

// the row's logits: the softmax over the list of three is (0.40, 0.35, 0.25)
std::vector<float> fixed_logits() { return {std::log(0.40f), std::log(0.35f), std::log(0.25f)}; }

// the sampler's Philox 4x32-10: the test's own stream (philox_ref.hpp), not the sampler's

// the counter of a redraw, the rule written out here: a mask flips bit 63, a bias alone bit 62, a mask and a bias together the mask's bit
uint64_t redraw_counter(uint64_t counter, bool has_mask, bool has_bias) {
    if (has_mask) return counter ^ kMaskBit;
    if (has_bias) return counter ^ kBiasBit;
    return counter;
}

// the token a draw picks over the list of three, and whether the draw sat on a boundary (then the test does not say)
int pick_over_three(float u, bool* on_boundary) {
    const double bounds[kVocab] = {kP0, kP0 + kP1, 1.0};
    for (int i = 0; i < kVocab; ++i)
        if (std::fabs((double) u - bounds[i]) < kOnBoundary) {
            *on_boundary = true;
            return -1;
        }
    *on_boundary = false;
    for (int i = 0; i < kVocab; ++i)
        if ((double) u < bounds[i]) return i;
    return kVocab - 1;
}

// the token a draw picks over the two a mask leaves (0.35 and 0.25 of the old list)
int pick_over_two(float u, bool* on_boundary) {
    if (std::fabs((double) u - kShare1) < kOnBoundary) {
        *on_boundary = true;
        return -1;
    }
    *on_boundary = false;
    return (double) u < kShare1 ? 1 : 2;
}

// the model: the same three logits at every step, and a position that moves on
class FixedModel final : public bk::OpModel {
public:
    explicit FixedModel(bk::Device& dev) : dev_(dev) {}

    bk::Device& device() override { return dev_; }
    bool step(int token, std::vector<float>* logits, int& greedy, std::string& err) override {
        (void) token;
        if (logits != nullptr) *logits = fixed_logits();
        greedy = 0;   // the largest of the three, the lowest id among equals
        err.clear();
        ++pos_;
        return true;
    }
    bool step_batch(const int32_t* tokens, int n, bk::HeadRows, std::vector<float>* logits, std::vector<int>* greedy, std::string& err) override {
        for (int i = 0; i < n; ++i) {
            int pick = 0;
            std::vector<float>* row = (logits != nullptr && i == n - 1) ? logits : nullptr;
            if (!step(tokens[i], row, pick, err)) return false;
            if (greedy != nullptr) (*greedy)[(size_t) i] = pick;
        }
        return true;
    }
    int max_rows() const override { return 1; }
    bool reset(std::string& err) override {
        pos_ = 0;
        err.clear();
        return true;
    }
    int position() const override { return pos_; }
    int capacity() const override { return 0; }
    int vocab() const override { return kVocab; }
    std::string startup() const override { return "the fixed model of three tokens"; }

private:
    bk::Device& dev_;
    int pos_ = 0;
};

// the window of one token at the draw number `counter`: the row's own pick
int window(md::ModelSession& s, uint64_t counter, int32_t& fed) {
    basalt::kernels::SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 1.0f;
    sp.top_k = kVocab;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    sp.seed = kSeed;
    sp.counter = counter;
    md::DecodeRequest dr;
    dr.tokens = &fed;
    dr.n_tokens = 1;
    dr.pos = (int64_t) counter;
    dr.sampling = &sp;
    int32_t next = -1;
    dr.next_token = &next;
    const md::Result r = s.decode_window(dr);
    if (!r.ok()) {
        CHECK_MSG(false, "the window at %llu: %s", (unsigned long long) counter, r.message.c_str());
        return -1;
    }
    return next;
}

// what the rows said: the checks that failed, the rows a mask refused, and the two shares
struct Counts {
    int wrong = 0;         ///< the checks that failed
    int refused = 0;       ///< the rows whose own pick was the token the mask bans
    int share_one = 0;     ///< the redraw gave the first of the two tokens a mask leaves
    int share_two = 0;     ///< and the second
    int rule_one = 0;      ///< the rule's own count of the same rows
    int on_boundary = 0;   ///< the draws that sat on a cumulative, which the test does not say
    bool failed = false;   ///< a call of the session failed
};

// one check of what the session gave against what the rule gives
void check_pick(Counts& c, uint64_t counter, const char* what, int got, int want) {
    if (got == want) return;
    ++c.wrong;
    if (c.wrong <= kPrint) std::printf("  row %llu: %s gave %d, the rule's %d\n", (unsigned long long) counter, what, got, want);
}

// the row at the draw number `counter`: the window, the row's own pick, and the redraws under a mask, under a bias and under both
void check_row(md::ModelSession& s, uint64_t counter, Counts& c) {
    int32_t fed = 0;
    const int own = window(s, counter, fed);
    if (own < 0) {
        c.failed = true;
        return;
    }
    bool edge = false;
    const int want_own = pick_over_three(philox_ref::uniform(kSeed, counter), &edge);
    if (edge) ++c.on_boundary;
    else check_pick(c, counter, "the session's pick", own, want_own);

    // a redraw with neither mask nor bias is the row's own draw, bit for bit
    int32_t plain = -1;
    if (!s.resample_row(0, nullptr, nullptr, plain).ok()) {
        c.failed = true;
        return;
    }
    check_pick(c, counter, "the plain redraw", plain, own);

    // the mask leaves two tokens, and the draw is the row's own number with the mask's bit
    int32_t masked = -1;
    if (!s.resample_row(0, kMaskBanTop, nullptr, masked).ok()) {
        c.failed = true;
        return;
    }
    bool edge_mask = false;
    const int want_mask = pick_over_two(philox_ref::uniform(kSeed, redraw_counter(counter, true, false)), &edge_mask);
    if (edge_mask) ++c.on_boundary;
    else check_pick(c, counter, "the masked redraw", masked, want_mask);

    // a second redraw of the same row: the same draw again, as the device sessions give
    int32_t again = -1;
    if (!s.resample_row(0, kMaskBanTop, nullptr, again).ok()) {
        c.failed = true;
        return;
    }
    check_pick(c, counter, "the second masked redraw", again, masked);

    // the bias alone: the row's own number with the bias's bit, and the same two tokens
    int32_t biased = -1;
    if (!s.resample_row(0, nullptr, kBiasBanTop.data(), biased).ok()) {
        c.failed = true;
        return;
    }
    bool edge_bias = false;
    const int want_bias = pick_over_two(philox_ref::uniform(kSeed, redraw_counter(counter, false, true)), &edge_bias);
    if (edge_bias) ++c.on_boundary;
    else check_pick(c, counter, "the biased redraw", biased, want_bias);

    // a mask and a bias together: the mask's bit, and so the masked draw
    int32_t both = -1;
    if (!s.resample_row(0, kMaskBanTop, kBiasBanTop.data(), both).ok()) {
        c.failed = true;
        return;
    }
    check_pick(c, counter, "the masked and biased redraw", both, masked);

    // the shares of the two tokens a mask leaves, over the rows whose own pick was the token the mask bans
    if (own == 0) {
        ++c.refused;
        c.share_one += masked == 1;
        c.share_two += masked == 2;
        if (!edge_mask) c.rule_one += want_mask == 1;   // the rule's own count over the same rows
    }
}

}  // namespace

int main() {
    fake::FakeDevice dev(bk::DeviceDesc{}, fake::Faults{});
    FixedModel model(dev);
    md::OpSession s(model, "fixed");
    Counts c;
    for (int i = 0; i < kRows && !c.failed; ++i) check_row(s, (uint64_t) i, c);

    CHECK_MSG(!c.failed, "a call of the session failed");
    CHECK_MSG(c.wrong == 0, "%d checks failed: the session's redraws gave another token than the rule's", c.wrong);
    CHECK_MSG(c.refused > 1000, "only %d rows were refused a token", c.refused);
    if (c.refused > 1000) {
        CHECK_MSG(c.share_one == c.rule_one && c.share_two == c.refused - c.rule_one, "the redraw gave token 1 %d times, the rule's %d", c.share_one, c.rule_one);
        const double one = (double) c.rule_one / (double) c.refused;
        const double sigma = std::sqrt(kShare1 * (1.0 - kShare1) / (double) c.refused);
        CHECK_MSG(std::fabs(one - kShare1) < kSigmaLimit * sigma, "the rule's share of the first token is %.4f, the expected %.4f", one, kShare1);
        std::printf("redraw: %d rows refused token 0, the redraw gave token 1 %d times (%.4f) and token 2 %d times (%.4f), the rule's %.4f\n", c.refused, c.share_one,
                    (double) c.share_one / (double) c.refused, c.share_two, (double) c.share_two / (double) c.refused, kShare1);
    }
    std::printf("redraw: %d rows, %d on a boundary, %d wrong\n", kRows, c.on_boundary, c.wrong);
    std::printf(g_fail == 0 ? "op_session_redraw_test: ok\n" : "op_session_redraw_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
