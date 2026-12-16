// src/spec/spec_run.cpp - the speculative decoding loop and the runner call (2823). See spec_run.hpp.
#include "spec/spec_run.hpp"

#include <algorithm>

namespace basalt::spec {

namespace {

/// One generation in progress: the target and drafter, the committed length and the anchor (the last committed token,
/// not yet run through the target, at position `pos`).
struct Loop {
    Verifier& target;
    Drafter* drafter;
    const GenerateRequest& req;
    GenerateResult& out;
    std::string& err;
    int64_t pos = 0;
    int32_t anchor = 0;
    bool done = false;
    std::vector<int32_t> picks;
    std::vector<float> taps;

    Loop(Verifier& t, Drafter* d, const GenerateRequest& r, GenerateResult& o, std::string& e)
        : target(t), drafter(d), req(r), out(o), err(e) {}

    /// Appends one generated token and ends the run on the stop token or when max_new tokens exist.
    void push(int32_t token) {
        out.tokens.push_back(token);
        if (token == req.stop_token && req.stop_token >= 0) {
            out.stop = StopReason::StopToken;
            done = true;
        } else if ((int) out.tokens.size() >= req.max_new) {
            out.stop = StopReason::MaxNew;
            done = true;
        }
    }

    /// Runs one window and checks the answer has a pick per row and a tap row per row.
    bool run_window(const std::vector<int32_t>& tokens, int64_t at) {
        const int n = (int) tokens.size();
        if (!target.verify(tokens.data(), n, at, picks, taps, err)) return false;
        if ((int) picks.size() != n) {
            err = "spec run: the target returned " + std::to_string(picks.size()) + " picks for " + std::to_string(n) + " rows";
            return false;
        }
        if (drafter && taps.size() != (size_t) n * (size_t) target.tap_width()) {
            err = "spec run: the target returned the wrong number of tapped values";
            return false;
        }
        return true;
    }

    /// Hands the drafter the tapped rows of n_rows kept positions starting at `at`.
    bool commit(int n_rows, int64_t at) { return !drafter || drafter->commit(taps.data(), n_rows, at, err); }
};

bool check_request(const Verifier& target, const Drafter* drafter, const GenerateRequest& req, std::string& err) {
    if (req.prompt.empty()) { err = "spec run: the prompt is empty"; return false; }
    if (req.max_new < 1) { err = "spec run: max_new must be at least 1"; return false; }
    if ((int64_t) req.prompt.size() > target.capacity()) { 
        err = "spec run: the prompt has " + std::to_string(req.prompt.size()) + " tokens but the cache holds " +
              std::to_string(target.capacity()) + " positions; shorten the prompt and leave room for the generated tokens";
        return false;
    }
    if (drafter && target.tap_width() <= 0) {
        err = "spec run: the target exposes no tap rows, so no drafter can be used; run without one (spec.drafter=off)";
        return false;
    }
    if (drafter && target.tap_width() != drafter->tap_width()) {
        err = "spec run: the drafter needs tap rows of width " + std::to_string(drafter->tap_width()) +
              " and the target gives width " + std::to_string(target.tap_width()) + "; the two must match";
        return false;
    }
    return true;
}

/// Asks the drafter for the block after the anchor, as many drafts as the run still needs and the cache has room for.
bool draft_block(Loop& s, std::vector<int32_t>& drafts) {
    drafts.clear();
    if (!s.drafter) return true;
    const int64_t remaining = s.req.max_new - (int64_t) s.out.tokens.size();   // tokens still wanted, at least 1
    const int64_t room = s.target.capacity() - s.pos - 1;                      // rows past the anchor that fit
    const int64_t most = std::min(remaining - 1, room);
    if (most <= 0) return true;
    DraftBlock block;
    if (!s.drafter->draft(s.anchor, s.pos, block, s.err)) return false;
    const size_t keep = std::min(block.tokens.size(), (size_t) most);
    drafts.assign(block.tokens.begin(), block.tokens.begin() + (ptrdiff_t) keep);
    return true;
}

/// One round: draft, verify anchor + drafts in one window, keep the accepted prefix and the target's own pick.
bool round(Loop& s) {
    std::vector<int32_t> drafts;
    if (!draft_block(s, drafts)) return false;
    const int k = (int) drafts.size();
    std::vector<int32_t> window;
    window.push_back(s.anchor);
    window.insert(window.end(), drafts.begin(), drafts.end());
    if (!s.run_window(window, s.pos)) return false;
    ++s.out.target_passes;
    Verdict verdict;
    if (!greedy_accept(drafts.data(), k, s.picks.data(), (int) s.picks.size(), verdict, s.err)) return false;
    KvWindow kv;
    kv.committed = (int) s.pos;
    if (!kv_begin(kv, k + 1, s.err) || !kv_commit(kv, 1 + verdict.accepted, s.err)) return false;
    if (!s.commit(1 + verdict.accepted, s.pos)) return false;
    s.out.stats.drafted += (uint64_t) k;
    s.out.stats.accepted += (uint64_t) verdict.accepted;
    for (int32_t t : verdict.committed) {
        s.push(t);
        if (s.done) break;
    }
    s.anchor = verdict.committed.back();
    s.pos = kv.committed;
    return true;
}

}  // namespace

bool generate_greedy(Verifier& target, Drafter* drafter, const GenerateRequest& req, GenerateResult& out,
                     std::string& err) {
    out = GenerateResult{};
    if (!check_request(target, drafter, req, err)) return false;
    if (drafter) {
        out.stats.method = drafter->decl().method;
        out.stats.k = drafter->decl().block_size;
    }
    Loop s(target, drafter, req, out, err);
    if (!s.run_window(req.prompt, 0) || !s.commit((int) req.prompt.size(), 0)) return false;
    s.pos = (int64_t) req.prompt.size();
    s.anchor = s.picks.back();
    s.push(s.anchor);
    while (!s.done) {
        if (s.pos >= target.capacity()) {   // the anchor has no row left to run in
            out.stop = StopReason::Capacity;
            break;
        }
        if (!round(s)) return false;
    }
    return true;
}

namespace {

/// What the runner call decided: the choice, the line to print, the drafter built for it (none when it runs without one).
struct Setup {
    SpecChoice choice;
    std::string log;
    std::unique_ptr<Drafter> drafter;
};

/// Builds the chosen drafter. Auto falls back to no drafter, saying why; a named drafter that cannot be built is an
/// error, as is a missing factory for one.
bool build_drafter(const SpecRunConfig& cfg, const SpecRequest& want, Setup& s, std::string& err) {
    const DrafterDecl* decl = nullptr;
    for (const DrafterDecl& d : cfg.found)   // the entry select_drafter judged: same name, tied to this pack
        if (d.name == s.choice.drafter && d.block_size > 0 && drafter_tied_to(d.target, cfg.pack)) { decl = &d; break; }
    std::string why;
    if (!decl) why = "the chosen drafter is not among those found";
    else if (!cfg.make_drafter) why = "this runner has no way to load drafters";
    else if ((s.drafter = cfg.make_drafter(*decl, why)) == nullptr && why.empty()) why = "the drafter could not be loaded";
    if (s.drafter) return true;
    if (want.mode == SpecMode::Named) {
        err = "spec: error: the drafter '" + s.choice.drafter + "' could not be used: " + why;
        return false;
    }
    s.log = "spec: none: the drafter '" + s.choice.drafter + "' could not be used: " + why;
    s.choice = SpecChoice{};
    return true;
}

}  // namespace

bool run_with_spec(Verifier& target, const SpecRunConfig& cfg, const GenerateRequest& req, SpecRunResult& out,
                   std::string& err) {
    out = SpecRunResult{};
    const SpecRequest want = parse_spec_request(cfg.spec_value);
    Setup s;
    s.choice = select_drafter(want, cfg.pack, cfg.found);
    s.log = s.choice.log;
    if (s.choice.error) {
        err = s.choice.log;
        return false;
    }
    if (s.choice.enabled && !build_drafter(cfg, want, s, err)) return false;
    if (!generate_greedy(target, s.drafter.get(), req, out.gen, err)) return false;
    out.choice = s.choice;
    out.log = s.log;
    return true;
}

std::string result_header(const std::string& base_header) {
    return base_header.empty() ? spec_csv_header() : base_header + "," + spec_csv_header();
}

std::string result_row(const std::string& base_row, const SpecStats& stats) {
    return base_row.empty() ? spec_csv_fields(stats) : base_row + "," + spec_csv_fields(stats);
}

}  // namespace basalt::spec
