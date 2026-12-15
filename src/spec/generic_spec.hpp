// src/spec/generic_spec.hpp - generic speculative decoding (2823), the same for every model.
//
// See generic_spec.cpp.
#pragma once

#include "moe/pack_identity.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::spec {

/// What a drafter declares about itself: its method, its name, the target hidden-state layers it taps, how many
/// tokens it drafts per block, and the identity of the target pack it was made for.
struct DrafterDecl {
    std::string method;                 // "dspark", "mtp", "ngram", ...
    std::string name;                   // the drafter's own name, for an explicit pick
    std::vector<int> tap_layers;
    int block_size = 0;
    basalt::moe::PackIdentity target{};         // the target pack's identity; all zero = untied, never compatible
};

enum class SpecMode { Auto, Off, Named };

struct SpecRequest {
    SpecMode mode = SpecMode::Auto;     // Auto: use a compatible drafter when there is one
    std::string name;                   // Named: the drafter asked for
};

struct SpecChoice {
    bool enabled = false;
    bool error = false;                 // an explicit pick that cannot be used
    std::string method = "none";        // reported as "spec: <method>"
    std::string drafter;
    int k = 0;                          // drafts per round
    std::string log;                    // one clear line saying what was chosen and why
};

/// Chooses the drafter for a loaded pack. Auto uses the first compatible drafter (compatible: its target identity
/// equals the pack's and neither is unset), by name order; none compatible runs without one ("spec: none").
SpecChoice select_drafter(const SpecRequest& req, const basalt::moe::PackIdentity& target,
                          const std::vector<DrafterDecl>& found);

/// Greedy acceptance: drafts[0..k) against the target's greedy picks picks[0..k] (picks[i] is the target's pick
/// after drafts[0..i-1] and the anchor). accepted = the longest matching prefix; committed = the accepted drafts
/// plus the target's own pick at the first mismatch (or after the last draft when all match).
struct Verdict {
    int accepted = 0;
    std::vector<int32_t> committed;
};
bool greedy_accept(const int32_t* drafts, int k, const int32_t* picks, int n_picks, Verdict& out, std::string& err);

/// Sampling-correct acceptance (Leviathan et al.): draft i is accepted with probability min(1, p_i / q_i), decided
/// by u_i in [0, 1). On the first rejection the caller samples the replacement from norm(max(p - q, 0)); when all
/// are accepted it samples the bonus token from the target's last distribution.
struct SamplingVerdict {
    int accepted = 0;
    bool all_accepted = false;
};
bool sampling_accept(const double* p, const double* q, const double* u, int k, SamplingVerdict& out, std::string& err);
/// The residual distribution norm(max(p - q, 0)) over vocab entries; if it is all zero, p itself.
bool residual_distribution(const double* p, const double* q, int vocab, std::vector<double>& out, std::string& err);

/// The experts a verify window of n_tokens needs in one layer: picks is [n_tokens, top_k] row-major.
struct ExpertUse {
    int expert = 0;
    std::vector<int> tokens;            // the window rows that picked it, in row order
};
/// The union of the picks, sorted by expert, each with the rows that use it (misses are grouped by expert so each
/// expert is read once for the whole window).
bool expert_union(const int* picks, int n_tokens, int top_k, std::vector<ExpertUse>& out, std::string& err);

/// KV rollback bookkeeping for a verify window.
struct KvWindow {
    int committed = 0;                  // rows [0, committed) are committed
    int written = 0;                    // rows written by the open window, past committed
};
/// Opens a window of n_rows rows at the committed length.
bool kv_begin(KvWindow& w, int n_rows, std::string& err);
/// Keeps keep rows of the open window (accepted drafts + the anchor row); the rest are rolled back and overwritten
/// by the next write.
bool kv_commit(KvWindow& w, int keep, std::string& err);

/// Result columns: the spec method, k and the acceptance rate.
struct SpecStats {
    std::string method = "none";
    int k = 0;
    uint64_t drafted = 0;
    uint64_t accepted = 0;
};
std::string spec_csv_header();
std::string spec_csv_fields(const SpecStats& s);

/// The DSpark draft model's declaration, read from its config.json text.
struct DSparkConfig {
    DrafterDecl decl;
    int hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0;
    int markov_rank = 0, mask_token_id = -1;
    bool confidence_head = false, confidence_with_markov = false;
    std::string markov_type;
};
bool parse_dspark_config(const std::string& json, DSparkConfig& out, std::string& err);
/// Turns the spec.drafter value into a request: "auto" (or empty), "off", or a drafter's name.
SpecRequest parse_spec_request(const std::string& value);

/// The drafter's tie to its target: true only when both identities are set and equal.
bool drafter_tied_to(const basalt::moe::PackIdentity& drafter_target, const basalt::moe::PackIdentity& pack);

}  // namespace basalt::spec
