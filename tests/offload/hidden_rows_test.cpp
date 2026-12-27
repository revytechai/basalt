// tests/offload/hidden_rows_test.cpp - what a pass of the model leaves of its rows for a drafter (VulkanModel::last_pass, VulkanOptions::hidden_layers), and one row's logits (row_logits), on
// a Vulkan device over the pack of model_vulkan_test.
//
//   * each kept row is, bit for bit, what the attention half of the layer after reads: the per-op trace of a one-token step names it ("hc_attn_read");
//   * the same bits from windows of 1, 2 and 8 rows, with the fused ops and without, with the trace and without, and after the window was taken back;
//   * a model that was asked for none allocates nothing, gives none and runs the dispatches it ran; one that was asked runs one more a layer it keeps;
//   * a layer without a next one is refused, and a pass that failed leaves no rows.
#include "watched_model.hpp"

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
using namespace tiny;

namespace {

constexpr int kText = 16;
const std::vector<int> kLayers{2, 0, 1};   // not in the model's order: the drafter's order counts. The kinds of layer that read them: attention (3), delta-net (1, 2)

std::string g_path;

struct Model {
    Env e;
    q4::VulkanModel m;
    explicit Model(const std::vector<int>& layers, bool fusion = false) {
        open_or_skip(e);
        q4::VulkanOptions o;
        o.expert_card_slots = E;
        o.max_cells = 64;
        o.prefill_chunk = 8;
        o.rewind_windows = 1;
        o.fusion = fusion;
        o.hidden_layers = layers;
        std::string why;
        CHECK_MSG(m.open(*e.dev, modelpack::kProfile, g_path, o, why), "open: %s", why.c_str());
    }
    std::vector<float> hidden(int rows) {   // of the last pass, [rows][layers][N]
        const q4::VulkanModel::LastPass p = m.last_pass();
        CHECK_MSG(p.rows == rows, "the last pass left %d rows, not %d", p.rows, rows);
        if (p.rows != rows) return {};
        Span s = p.hidden;
        s.count = (uint64_t) rows * kLayers.size() * N;
        return download_floats(*e.dev, s);
    }
};

std::vector<int32_t> text() {
    std::mt19937 rng(21);
    std::vector<int32_t> t((size_t) kText);
    for (int32_t& x : t) x = (int32_t) (rng() % VOCAB);
    return t;
}

bool equal(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

struct Truth { std::vector<std::vector<float>> hidden, logits; };   // of each token, read one a step

// A trace of one op's outputs (StepTrace::only_op) is that op's part of the whole trace, in every layer, and the step gives the same logits: what model_run --routes records the router by.
void one_op_alone(const std::vector<int32_t>& t) {
    Model a({}), b({});
    std::string why;
    for (const int32_t token : t) {
        q4::StepTrace all, one;
        all.want_ops = one.want_ops = true;
        one.only_op = "router_logits";
        std::vector<float> la, lb;
        int pick = 0;
        CHECK_MSG(a.m.step(token, &la, pick, why, &all) && b.m.step(token, &lb, pick, why, &one), "a step: %s", why.c_str());
        std::vector<q4::TracedOp> want;
        for (const q4::TracedOp& o : all.ops)
            if (o.name == one.only_op) want.push_back(o);
        CHECK_MSG(want.size() == (size_t) LAYERS && one.ops.size() == want.size() && all.ops.size() > want.size(), "%zu router rows of %zu ops, alone %zu", want.size(), all.ops.size(), one.ops.size());
        for (size_t i = 0; i < std::min(want.size(), one.ops.size()); ++i)
            CHECK(one.ops[i].name == want[i].name && one.ops[i].layer == want[i].layer && one.ops[i].values.size() == (size_t) E && equal(one.ops[i].values, want[i].values));
        CHECK(equal(la, lb));
    }
}

// The rows as the trace of the step gives them, by name and layer; the same steps' hand-out must be those.
Truth one_by_one(const std::vector<int32_t>& t) {
    Model v(kLayers);
    Truth r;
    std::string why;
    for (const int32_t token : t) {
        q4::StepTrace trace;
        trace.want_ops = true;
        std::vector<float> logits, row, want;
        int pick = 0;
        CHECK_MSG(v.m.step(token, &logits, pick, why, &trace), "a step: %s", why.c_str());
        for (const int l : kLayers)
            for (const q4::TracedOp& o : trace.ops)
                if (o.name == "hc_attn_read" && o.layer == l + 1) want.insert(want.end(), o.values.begin(), o.values.end());
        CHECK(want.size() == kLayers.size() * N);
        CHECK_MSG(equal(v.hidden(1), want), "token %zu: the rows are not what the next layers read", r.hidden.size());
        CHECK(v.m.last_pass().tokens != nullptr && *v.m.last_pass().tokens == token);
        CHECK_MSG(v.m.row_logits(0, row, why) && equal(row, logits), "a step's logits as a row: %s", why.c_str());
        r.hidden.push_back(want);
        r.logits.push_back(logits);
    }
    return r;
}

void in_windows(const std::vector<int32_t>& t, const Truth& want, int rows, bool fusion) {
    Model v(kLayers, fusion);
    std::string why;
    char what[64];
    std::snprintf(what, sizeof what, "windows of %d%s", rows, fusion ? ", fused ops" : "");
    v.m.arm_rewind(true);
    for (int at = 0; at < kText; at += rows) {
        std::vector<int> picks;
        std::vector<float> row;
        int pick = 0;
        const bool ok = rows == 1 ? v.m.step(t[(size_t) at], nullptr, pick, why, nullptr) : v.m.step_batch(&t[(size_t) at], rows, HeadRows::All, nullptr, &picks, why, nullptr);
        CHECK_MSG(ok, "%s: %s", what, why.c_str());
        if (rows > 1 && at + rows == kText) CHECK_MSG(v.m.rewind_to(at + 1, why), "%s: taken back: %s", what, why.c_str());   // what the pass left stays
        const std::vector<float> got = v.hidden(rows);
        for (int r = 0; r < rows; ++r) {
            const size_t n = kLayers.size() * N, token = (size_t) (at + r);
            CHECK_MSG(got.size() == n * (size_t) rows && std::memcmp(&got[(size_t) r * n], want.hidden[token].data(), n * 4) == 0, "%s: the hidden states of token %zu", what, token);
            CHECK_MSG(v.m.row_logits(r, row, why) && equal(row, want.logits[token]), "%s: the logits of token %zu %s", what, token, why.c_str());
            CHECK(v.m.last_pass().tokens[r] == t[token]);
        }
        CHECK(!v.m.row_logits(rows, row, why) && !v.m.row_logits(-1, row, why));
    }
}

uint64_t dispatches(Model& v, const std::vector<int32_t>& t, int rows) {
    std::string why;
    std::vector<int> picks;
    int pick = 0;
    VulkanDevice::ProfReport rep;
    CHECK(v.e.dev->profile_begin(4096).ok);
    CHECK_MSG(rows == 1 ? v.m.step(t[0], nullptr, pick, why, nullptr) : v.m.step_batch(t.data(), rows, HeadRows::All, nullptr, &picks, why, nullptr), "%s", why.c_str());
    CHECK(v.e.dev->profile_end(rep).ok);
    return rep.dispatches * 1000 + rep.copies;
}

void costs_what_is_asked(const std::vector<int32_t>& t) {
    for (const bool fusion : {false, true}) {
        Model none({}, fusion), kept(kLayers, fusion);
        CHECK(kept.m.memory().scratch - none.m.memory().scratch == 8 * kLayers.size() * N * 4);
        for (const int rows : {1, 2, 8}) {
            const uint64_t a = dispatches(none, t, rows), b = dispatches(kept, t, rows);
            std::printf("%d rows%s: %llu dispatches and %llu copies, %llu and %llu with %zu layers kept\n", rows, fusion ? ", fused ops" : "", (unsigned long long) (a / 1000), (unsigned long long) (a % 1000),
                        (unsigned long long) (b / 1000), (unsigned long long) (b % 1000), kLayers.size());
            CHECK(b == a + kLayers.size() * 1000);
            CHECK(none.m.last_pass().rows == 0 && none.m.last_pass().tokens == nullptr);
        }
    }
}

void refuses(const std::vector<int32_t>& t) {
    for (const int layer : {-1, LAYERS - 1, LAYERS}) {
        Env e;
        open_or_skip(e);
        q4::VulkanModel m;
        q4::VulkanOptions o;
        o.expert_card_slots = E;
        o.max_cells = 64;
        o.hidden_layers = {0, layer};
        std::string why;
        CHECK_MSG(!m.open(*e.dev, modelpack::kProfile, g_path, o, why) && has(why, "hidden_layers"), "layer %d: %s", layer, why.c_str());
    }
    Model v(kLayers);
    std::string why;
    std::vector<int> picks;
    std::vector<float> row;
    CHECK(v.m.last_pass().rows == 0 && !v.m.row_logits(0, row, why));
    // what a wider window left on the device is not a later pass's
    CHECK(v.m.step_batch(t.data(), 8, HeadRows::All, nullptr, &picks, why, nullptr) && v.m.row_logits(7, row, why));
    CHECK(v.m.step_batch(t.data(), 2, HeadRows::All, nullptr, &picks, why, nullptr) && v.m.row_logits(1, row, why) && !v.m.row_logits(2, row, why));
    CHECK(v.m.step_batch(t.data(), 4, HeadRows::None, nullptr, &picks, why, nullptr));
    CHECK(v.m.last_pass().rows == 4 && !v.m.row_logits(0, row, why));   // a prompt's chunk has hidden states and no logits
    const std::vector<int32_t> outside{t[0], VOCAB};
    CHECK(!v.m.step_batch(outside.data(), 2, HeadRows::All, nullptr, &picks, why, nullptr));
    CHECK(v.m.last_pass().rows == 0);
}

}  // namespace

int main() {
    synth::TempDir dir;
    g_path = write_small_model(dir.path);
    const std::vector<int32_t> t = text();
    one_op_alone(t);
    const Truth want = one_by_one(t);
    for (const int rows : {1, 2, 8})
        for (const bool fusion : {false, true}) in_windows(t, want, rows, fusion);
    costs_what_is_asked(t);
    refuses(t);
    return finish("hidden_rows_test");
}
