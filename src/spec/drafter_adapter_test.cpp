// drafter_adapter_test.cpp - existing-style DSpark backends (window index, begin/end draft) behind the generic interface.
#include "spec/drafter_adapter.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
static void expect(bool ok, const std::string& what) {
    if (!ok) { ++fails; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
}

namespace {

// Stands in for a per-model drafter of the windowed shape: features injected per window, a block drafted with
// draft_begin/draft_end, drafts and confidences in fixed arrays.
struct ModelShaped {
    int window = 3;
    std::vector<int64_t> committed;
    int begin_calls = 0, end_calls = 0;
    int n_out = 4;
    bool inject(int w, int64_t pos0, int n_rows) {
        if (w != window) return false;
        for (int r = 0; r < n_rows; ++r) committed.push_back(pos0 + r);
        return true;
    }
    bool draft_begin(int w, int32_t anchor, int64_t) { ++begin_calls; return w == window && anchor >= 0; }
    bool draft_end(int32_t* token, float* conf, int& n) {
        ++end_calls;
        n = n_out < 8 ? n_out : 8;
        for (int i = 0; i < n; ++i) { token[i] = 100 + i; conf[i] = 0.5f; }
        return true;
    }
};

struct Backend {
    ModelShaped* m;
    basalt::spec::DrafterDecl d;
    bool bad_conf = false;
    const basalt::spec::DrafterDecl& decl() const { return d; }
    int tap_width() const { return 12; }
    bool commit(const float*, int n_rows, int64_t pos0, std::string& err) {
        if (!m->inject(m->window, pos0, n_rows)) { err = "inject failed"; return false; }
        return true;
    }
    bool draft(int32_t anchor, int64_t pos, basalt::spec::DraftBlock& out, std::string& err) {
        if (!m->draft_begin(m->window, anchor, pos)) { err = "draft_begin failed"; return false; }
        int32_t tok[8];
        float conf[8];
        int n = 0;
        if (!m->draft_end(tok, conf, n)) { err = "draft_end failed"; return false; }
        out.tokens.assign(tok, tok + n);
        out.confidence.assign(conf, conf + (bad_conf ? n - 1 : n));
        return true;
    }
};

}  // namespace

int main() {
    ModelShaped m;
    basalt::spec::DrafterDecl decl;
    decl.method = "dspark";
    decl.name = "windowed-stand-in";
    decl.block_size = 5;
    decl.tap_layers = {1, 2};
    decl.target[0] = 1;
    Backend b{&m, decl};
    std::unique_ptr<basalt::spec::Drafter> g = basalt::spec::adapt_drafter(std::move(b));
    std::string err;
    expect(g->decl().name == "windowed-stand-in" && g->tap_layers() == std::vector<int>({1, 2}), "declaration passes through");
    expect(g->tap_width() == 12, "tap width passes through");
    std::vector<float> taps(36, 0.0f);
    expect(g->commit(taps.data(), 3, 10, err) && m.committed == std::vector<int64_t>({10, 11, 12}), "commit reaches the window");
    basalt::spec::DraftBlock out;
    expect(g->draft(7, 13, out, err), "draft succeeds: " + err);
    expect(out.tokens == std::vector<int32_t>({100, 101, 102, 103}), "drafts pass through");
    expect(out.confidence.size() == 4 && m.begin_calls == 1 && m.end_calls == 1, "begin and end each called once");

    // a backend that returns more drafts than its block size is refused, and leaves nothing behind
    ModelShaped m2;
    m2.n_out = 6;
    Backend b2{&m2, decl};
    auto g2 = basalt::spec::adapt_drafter(std::move(b2));
    out.tokens = {1};
    expect(!g2->draft(7, 13, out, err) && out.tokens.empty() && err.find("block size") != std::string::npos, "too many drafts refused: " + err);

    // a backend whose confidence count differs from its draft count is refused
    ModelShaped m4;
    Backend b4{&m4, decl};
    b4.bad_conf = true;
    auto g4 = basalt::spec::adapt_drafter(std::move(b4));
    expect(!g4->draft(7, 13, out, err) && out.tokens.empty() && err.find("confidence") != std::string::npos,
           "confidence count mismatch refused: " + err);

    // a failing backend reports its error and leaves nothing behind
    ModelShaped m3;
    Backend b3{&m3, decl};
    auto g3 = basalt::spec::adapt_drafter(std::move(b3));
    out.tokens = {5};
    expect(!g3->draft(-1, 13, out, err) && err == "draft_begin failed" && out.tokens.empty(), "backend failure passes through");

    if (fails) return 1;
    std::printf("drafter_adapter_test: all ok\n");
    return 0;
}
