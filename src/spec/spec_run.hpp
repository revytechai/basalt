// src/spec/spec_run.hpp - the speculative decoding loop and the call a runner makes (2823), the same for every model.
//
// A runner gives this code its target model as a Verifier (the k-token verify pass: n rows through the model, the
// greedy pick after each row, and the tapped hidden states a drafter wants) and the drafters it found next to the
// pack. run_with_spec chooses the drafter (select_drafter: auto, off or named), runs the greedy decode loop and hands
// back the tokens, the one log line saying what was chosen ("spec: none: ..." when no drafter is used) and the spec_*
// result columns. With no drafter the loop is a plain decode loop of one-row windows, so the output is the same
// either way: a drafter changes how many target passes a token costs, never the tokens.
#pragma once

#include "spec/drafter.hpp"
#include "spec/generic_spec.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::spec {

/// The target model's k-token verify pass, as the loop sees it.
class Verifier {
public:
    virtual ~Verifier() = default;
    /// Width of one tapped row: the tap layers' hidden states concatenated; 0 when the target taps nothing.
    virtual int tap_width() const = 0;
    /// How many positions the target's KV cache holds; no window may run past it.
    virtual int64_t capacity() const = 0;
    /// Runs tokens[0..n) at positions pos .. pos + n - 1, the rows past pos - 1 written over whatever a rejected
    /// window left there. picks gets n entries: the target's greedy pick after each row. taps gets [n, tap_width()].
    virtual bool verify(const int32_t* tokens, int n, int64_t pos, std::vector<int32_t>& picks,
                        std::vector<float>& taps, std::string& err) = 0;
};

enum class StopReason { MaxNew, StopToken, Capacity };

struct GenerateRequest {
    std::vector<int32_t> prompt;        // at least one token
    int max_new = 0;                    // tokens to generate, at least 1
    int32_t stop_token = -1;            // generation ends after this token; negative: none
};

struct GenerateResult {
    std::vector<int32_t> tokens;        // the generated tokens (not the prompt)
    SpecStats stats;                    // method "none", k 0 and no drafts when no drafter was used
    StopReason stop = StopReason::MaxNew;
    uint64_t target_passes = 0;         // verify calls after the prompt
};

/// Greedy decoding of req on `target`, with `drafter` (nullptr: none) proposing blocks. The prompt goes through the
/// target in one window and its tapped rows to the drafter; then each round drafts after the last committed token (the
/// anchor), verifies anchor + drafts in one window, keeps the accepted prefix plus the target's own pick
/// (greedy_accept) and gives the drafter the tapped rows of the kept positions. False, with err set, for an empty
/// prompt, max_new < 1, a prompt that does not fit the cache, a drafter whose tap width differs from the target's (a
/// target that taps nothing has width 0, so no drafter can use it), or a failure of the target or the drafter; a
/// drafter that fails in the middle of a run is an error, never a silent switch to no drafter.
bool generate_greedy(Verifier& target, Drafter* drafter, const GenerateRequest& req, GenerateResult& out,
                     std::string& err);

/// Makes a drafter from its declaration (loads its weights); false with err when it cannot.
using DrafterFactory = std::function<std::unique_ptr<Drafter>(const DrafterDecl&, std::string& err)>;

struct SpecRunConfig {
    std::string spec_value;                 // the spec.drafter value: "auto" (or empty), "off", or a drafter's name
    basalt::moe::PackIdentity pack{};       // the loaded pack's source identity
    std::vector<DrafterDecl> found;         // the drafters next to the pack (find_drafters)
    DrafterFactory make_drafter;            // builds the chosen drafter
};

struct SpecRunResult {
    GenerateResult gen;
    SpecChoice choice;
    std::string log;                        // the line to print: what was chosen and why, or why a drafter fell back
};

/// The call a runner makes: chooses the drafter, runs generate_greedy and fills `out`. Auto falls back to no drafter
/// (logging why) when the chosen drafter cannot be built; a named drafter that is missing, not tied to this pack or
/// not buildable is an error, and nothing runs.
bool run_with_spec(Verifier& target, const SpecRunConfig& cfg, const GenerateRequest& req, SpecRunResult& out,
                   std::string& err);

/// A result row's header and values with the spec_* columns after the runner's own.
std::string result_header(const std::string& base_header);
std::string result_row(const std::string& base_row, const SpecStats& stats);

}  // namespace basalt::spec
