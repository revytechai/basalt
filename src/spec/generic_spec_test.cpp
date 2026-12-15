// src/spec/generic_spec_test.cpp - generic speculative decoding (2823): drafter selection (auto, off, named, no
// compatible drafter), greedy and sampling-correct acceptance, the expert union of a verify window, KV rollback,
// the result columns and the DSpark config reader.
#include "spec/generic_spec.hpp"

#include <clocale>
#include <cmath>
#include <cstdio>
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
basalt::moe::PackIdentity id(uint8_t fill) {
    basalt::moe::PackIdentity p;
    p.fill(fill);
    return p;
}
bool has(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

void test_select() {
    const basalt::moe::PackIdentity pack = id(0x11), other = id(0x22), none = id(0);
    DrafterDecl good{"dspark", "ergo-dspark", {1, 16, 31, 46, 61}, 8, pack};
    DrafterDecl wrong{"dspark", "other-dspark", {1}, 8, other};
    DrafterDecl untied{"mtp", "untied", {}, 2, none};
    std::string err;

    SpecChoice c = select_drafter({}, pack, {wrong, good, untied});
    expect(c.enabled && !c.error && c.method == "dspark" && c.drafter == "ergo-dspark" && c.k == 8,
           "auto uses the compatible drafter by default");
    expect(has(c.log, "dspark"), "auto logs the drafter it uses");

    c = select_drafter({}, pack, {wrong, untied});
    expect(!c.enabled && !c.error && c.method == "none" && c.k == 0, "auto with no compatible drafter: spec none");
    expect(has(c.log, "spec: none"), "no compatible drafter is logged as spec: none");

    c = select_drafter({}, pack, {});
    expect(!c.enabled && c.method == "none" && has(c.log, "spec: none"), "no drafter at all: spec none");

    c = select_drafter({}, none, {good});
    expect(!c.enabled && c.method == "none", "a pack with no identity never matches a drafter");

    SpecRequest off{SpecMode::Off, ""};
    c = select_drafter(off, pack, {good});
    expect(!c.enabled && c.method == "none" && has(c.log, "off"), "off turns a compatible drafter off");

    SpecRequest named{SpecMode::Named, "ergo-dspark"};
    c = select_drafter(named, pack, {wrong, good});
    expect(c.enabled && c.drafter == "ergo-dspark", "named picks that drafter");

    SpecRequest named_wrong{SpecMode::Named, "other-dspark"};
    c = select_drafter(named_wrong, pack, {wrong, good});
    expect(c.error && !c.enabled, "named drafter tied to another pack is an error");

    SpecRequest missing{SpecMode::Named, "nope"};
    c = select_drafter(missing, pack, {good});
    expect(c.error && !c.enabled, "named drafter that is not there is an error");

    DrafterDecl second{"mtp", "zz-mtp", {}, 3, pack};
    c = select_drafter({}, pack, {second, good});
    expect(c.drafter == "ergo-dspark", "auto picks by name order when several are compatible");
}

void test_greedy() {
    std::string err;
    Verdict v;
    const int32_t d1[] = {5, 6, 7};
    const int32_t p1[] = {5, 6, 9, 4};   // two match, then the target's own pick 9
    expect(greedy_accept(d1, 3, p1, 4, v, err), "greedy_accept runs");
    expect(v.accepted == 2 && v.committed == std::vector<int32_t>({5, 6, 9}), "greedy: prefix of 2 then correction");

    const int32_t p2[] = {5, 6, 7, 8};
    expect(greedy_accept(d1, 3, p2, 4, v, err), "greedy all");
    expect(v.accepted == 3 && v.committed == std::vector<int32_t>({5, 6, 7, 8}), "greedy: all accepted plus bonus");

    const int32_t p3[] = {1, 6, 7, 8};
    expect(greedy_accept(d1, 3, p3, 4, v, err), "greedy none");
    expect(v.accepted == 0 && v.committed == std::vector<int32_t>({1}), "greedy: first draft rejected");

    expect(greedy_accept(nullptr, 0, p3, 1, v, err) && v.accepted == 0 && v.committed == std::vector<int32_t>({1}),
           "greedy: k = 0 commits the target's pick");
    expect(!greedy_accept(d1, -1, p3, 4, v, err), "greedy refuses a negative k");
    expect(!greedy_accept(d1, 3, nullptr, 4, v, err), "greedy refuses null picks");
}

void test_sampling() {
    std::string err;
    SamplingVerdict s;
    const double p[] = {0.8, 0.3, 0.5};
    const double q[] = {0.4, 0.6, 0.5};
    const double u_all[] = {0.99, 0.49, 0.99};   // min(1, p/q) = 1, 0.5, 1
    expect(sampling_accept(p, q, u_all, 3, s, err), "sampling runs");
    expect(s.accepted == 3 && s.all_accepted, "sampling: all accepted");

    const double u_mid[] = {0.5, 0.5, 0.0};      // second rejected: 0.5 is not < 0.5
    expect(sampling_accept(p, q, u_mid, 3, s, err), "sampling mid");
    expect(s.accepted == 1 && !s.all_accepted, "sampling: rejected at the second draft");

    const double u_first[] = {1.0, 0.0, 0.0};    // min(1, p/q) = 1 for the first draft, and u = 1 is not below 1
    expect(!sampling_accept(p, q, u_first, 3, s, err), "sampling refuses u = 1 (a draw is in [0, 1))");

    const double q0[] = {0.0, 0.6, 0.5};
    expect(!sampling_accept(p, q0, u_all, 3, s, err), "sampling refuses q = 0");
    expect(!sampling_accept(p, q, u_all, -1, s, err), "sampling refuses a negative k");

    const double pp[] = {0.5, 0.2, 0.3};
    const double qq[] = {0.1, 0.6, 0.3};
    std::vector<double> r;
    expect(residual_distribution(pp, qq, 3, r, err), "residual runs");
    expect(r.size() == 3 && std::fabs(r[0] - 1.0) < 1e-12 && r[1] == 0.0 && r[2] == 0.0, "residual norm(max(p-q,0))");
    const double same[] = {0.5, 0.2, 0.3};
    expect(residual_distribution(pp, same, 3, r, err) && std::fabs(r[1] - 0.2) < 1e-12, "residual falls back to p");
}

void test_union() {
    std::string err;
    // 3 rows, top-2
    const int picks[] = {4, 1, 1, 7, 4, 7};
    std::vector<ExpertUse> u;
    expect(expert_union(picks, 3, 2, u, err), "union runs");
    expect(u.size() == 3, "union has 3 distinct experts");
    if (u.size() == 3) {
        expect(u[0].expert == 1 && u[0].tokens == std::vector<int>({0, 1}), "expert 1 used by rows 0 and 1");
        expect(u[1].expert == 4 && u[1].tokens == std::vector<int>({0, 2}), "expert 4 used by rows 0 and 2");
        expect(u[2].expert == 7 && u[2].tokens == std::vector<int>({1, 2}), "expert 7 used by rows 1 and 2");
    }
    const int dup[] = {3, 3};
    expect(expert_union(dup, 1, 2, u, err) && u.size() == 1 && u[0].tokens == std::vector<int>({0}),
           "a row picking one expert twice lists the row once");
    expect(expert_union(picks, 0, 2, u, err) && u.empty(), "no rows: empty union");
    expect(!expert_union(nullptr, 2, 2, u, err), "union refuses null picks");
    expect(!expert_union(picks, 2, 0, u, err), "union refuses top_k 0");
}

void test_kv() {
    std::string err;
    KvWindow w{10, 0};
    expect(kv_begin(w, 4, err) && w.written == 4 && w.committed == 10, "begin a window of 4");
    expect(!kv_begin(w, 2, err), "no window inside an open window");
    expect(kv_commit(w, 3, err) && w.committed == 13 && w.written == 0, "keep 3 of 4: rollback 1");
    expect(!kv_commit(w, 1, err), "commit without an open window");
    expect(kv_begin(w, 4, err), "begin again");
    expect(!kv_commit(w, 5, err), "cannot keep more than written");
    expect(!kv_commit(w, 0, err), "the anchor row is always kept");
    expect(kv_commit(w, 4, err) && w.committed == 17, "keep all");
    expect(!kv_begin(w, 0, err), "begin refuses 0 rows");
}

void test_csv() {
    expect(spec_csv_header() == "spec_method,spec_k,spec_acceptance", "csv header");
    SpecStats none;
    expect(spec_csv_fields(none) == "none,0,0", "csv: spec none");
    SpecStats s{"dspark", 8, 40, 30};
    expect(spec_csv_fields(s) == "dspark,8,0.75", "csv: dspark k 8 acceptance 0.75");
    SpecStats z{"dspark", 8, 0, 0};
    expect(spec_csv_fields(z) == "dspark,8,0", "csv: nothing drafted");
}

const char* kErgoDspark = R"({
  "architectures": ["DSparkDraftModel"],
  "block_size": 8,
  "dflash_config": {
    "attention_mode": "gqa",
    "confidence_head_with_markov": true,
    "enable_confidence_head": true,
    "markov_head_type": "vanilla",
    "markov_rank": 256,
    "mask_token_id": 4,
    "projector_type": "dspark",
    "target_layer_ids": [1, 16, 31, 46, 61]
  },
  "head_dim": 128,
  "hidden_size": 8192,
  "num_attention_heads": 64,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "vocab_size": 262144
})";

void test_dspark_config() {
    std::string err;
    DSparkConfig c;
    expect(parse_dspark_config(kErgoDspark, c, err), "ergo dspark config parses: " + err);
    expect(c.decl.method == "dspark" && c.decl.block_size == 8, "method dspark, block 8");
    expect(c.decl.tap_layers == std::vector<int>({1, 16, 31, 46, 61}), "tap layers 1 16 31 46 61");
    expect(c.hidden == 8192 && c.layers == 5 && c.heads == 64 && c.kv_heads == 8 && c.head_dim == 128 &&
               c.vocab == 262144,
           "geometry");
    expect(c.markov_rank == 256 && c.mask_token_id == 4 && c.confidence_head && c.confidence_with_markov &&
               c.markov_type == "vanilla",
           "markov and confidence heads");
    expect(!parse_dspark_config("{\"architectures\": [\"LlamaForCausalLM\"]}", c, err), "refuses another architecture");
    expect(!parse_dspark_config("not json", c, err), "refuses garbage");
    expect(!parse_dspark_config("{\"architectures\": [\"DSparkDraftModel\"]}", c, err), "refuses missing fields");

    expect(drafter_tied_to(id(1), id(1)), "tied: same identity");
    expect(!drafter_tied_to(id(1), id(2)), "not tied: another identity");
    expect(!drafter_tied_to(id(0), id(0)), "not tied: unset identities");
}


void test_dspark_refusals() {
    std::string err;
    DSparkConfig c;
    auto with = [](const std::string& from, const std::string& to) {
        std::string s = kErgoDspark;
        const size_t at = s.find(from);
        s.replace(at, from.size(), to);
        return s;
    };
    expect(!parse_dspark_config(with("\"block_size\": 8", "\"block_size\": 1000000000"), c, err), "refuses block_size 1e9");
    expect(!parse_dspark_config(with("\"markov_rank\": 256", "\"markov_rank\": -5"), c, err), "refuses markov_rank -5");
    expect(!parse_dspark_config(with("\"markov_rank\": 256", "\"markov_rank\": \"x\""), c, err), "refuses markov_rank as text");
    expect(!parse_dspark_config(with("\"block_size\": 8", "\"block_size\": 0x10"), c, err), "refuses a hex number");
    expect(!parse_dspark_config(with("\"block_size\": 8", "\"block_size\": +8"), c, err), "refuses a leading +");
    expect(!parse_dspark_config(with("[1, 16, 31, 46, 61]", "[1, 31, 16, 46, 61]"), c, err), "refuses taps out of order");
    expect(!parse_dspark_config(with("[1, 16, 31, 46, 61]", "[1, 16, 16, 46, 61]"), c, err), "refuses a tap twice");
    expect(!parse_dspark_config(with("\"mask_token_id\": 4", "\"mask_token_id\": 262144"), c, err), "refuses mask id past the vocab");
    expect(!parse_dspark_config(std::string(kErgoDspark) + " x", c, err), "refuses trailing text");
    expect(parse_dspark_config(with("\"markov_rank\": 256,", ""), c, err) && c.markov_rank == 0, "no markov_rank: 0");
    err.clear();
    expect(!parse_dspark_config("{\"architectures\": [\"LlamaForCausalLM\"]}", c, err) && has(err, "DSparkDraftModel"),
           "the architecture refusal names DSparkDraftModel");

    // a parsed config, given its name and target identity, is selectable
    expect(parse_dspark_config(kErgoDspark, c, err), "parse for selection");
    c.decl.name = "ergo-dspark";
    c.decl.target = id(0x11);
    SpecChoice s = select_drafter({}, id(0x11), {c.decl});
    expect(s.enabled && s.method == "dspark" && s.k == 8, "a parsed DSpark drafter tied to the pack is used");
    SpecChoice n = select_drafter(SpecRequest{SpecMode::Named, "ergo-dspark"}, id(0x11), {c.decl});
    expect(n.enabled && n.method == s.method && n.drafter == s.drafter && n.k == s.k, "named and auto agree on the drafter");
}

void test_csv_locale() {
    if (!std::setlocale(LC_NUMERIC, "de_DE.UTF-8"))
        std::printf("note: de_DE.UTF-8 not installed, csv locale check runs in the current locale\n");
    SpecStats s{"dspark", 8, 40, 30};
    const std::string f = spec_csv_fields(s);
    int commas = 0;
    for (char ch : f) commas += ch == ',';
    expect(commas == 2 && f == "dspark,8,0.75", "csv keeps '.' as the decimal point in a comma locale: " + f);
    std::setlocale(LC_NUMERIC, "C");
}


void test_more() {
    std::string err;
    Verdict v;
    const int32_t d[] = {5, 6, 7};
    const int32_t p[] = {5, 6, 7};
    expect(!greedy_accept(d, 3, p, 3, v, err) && has(err, "need 4"), "greedy refuses too few target picks");

    std::vector<double> r;
    const double nan_p[] = {NAN, 0.5, 0.5}, ok_q[] = {0.1, 0.1, 0.1}, inf_p[] = {INFINITY, 0.0, 0.0};
    expect(!residual_distribution(nan_p, ok_q, 3, r, err), "residual refuses NaN");
    expect(!residual_distribution(inf_p, ok_q, 3, r, err), "residual refuses infinity");

    SpecStats over{"dspark", 8, 10, 30};
    expect(spec_csv_fields(over) == "dspark,8,nan", "csv: accepted above drafted reports nan");
    SpecStats comma{"a,b", 2, 4, 2};
    expect(spec_csv_fields(comma) == "a_b,2,0.5", "csv: a comma in the method cannot add a column");

    expect(parse_spec_request("auto").mode == SpecMode::Auto && parse_spec_request("").mode == SpecMode::Auto, "auto");
    expect(parse_spec_request("off").mode == SpecMode::Off, "off");
    SpecRequest rq = parse_spec_request("ergo-dspark");
    expect(rq.mode == SpecMode::Named && rq.name == "ergo-dspark", "a name");

    const basalt::moe::PackIdentity pack = id(0x11), other = id(0x22);
    DrafterDecl zero{"mtp", "zero", {}, 0, pack};
    expect(!select_drafter({}, pack, {zero}).enabled, "auto skips a drafter that drafts no tokens");
    expect(select_drafter(SpecRequest{SpecMode::Named, "zero"}, pack, {zero}).error, "named refuses it");

    DrafterDecl tied_d{"dspark", "dup", {}, 8, pack}, untied{"dspark", "dup", {}, 8, other};
    for (int order = 0; order < 2; ++order) {
        std::vector<DrafterDecl> f = order ? std::vector<DrafterDecl>{untied, tied_d} : std::vector<DrafterDecl>{tied_d, untied};
        SpecChoice c = select_drafter(SpecRequest{SpecMode::Named, "dup"}, pack, f);
        expect(c.enabled && !c.error, "named finds the tied drafter among same-name ones, order " + std::to_string(order));
    }
    SpecChoice miss = select_drafter(SpecRequest{SpecMode::Named, "Auto"}, pack, {tied_d});
    expect(miss.error && has(miss.log, "spec: error") && has(miss.log, "dup") && has(miss.log, "auto and off"), "a missing name lists what was found");

    // fractional numbers are read the same in a comma locale
    const char* loc = std::setlocale(LC_NUMERIC, "de_DE.UTF-8");
    if (!loc) std::printf("note: de_DE.UTF-8 not installed, locale check runs in the current locale\n");
    DSparkConfig c;
    std::string cfg = std::string(kErgoDspark);
    cfg.insert(cfg.rfind('}'), ", \"rms_norm_eps\": 1e-12, \"x\": 0.5 ");
    expect(parse_dspark_config(cfg, c, err), "fractional JSON numbers parse: " + err);
    std::setlocale(LC_NUMERIC, "C");
}

void test_unicode() {
    std::string err;
    DSparkConfig c;
    std::string cfg = std::string(kErgoDspark);
    cfg.insert(cfg.rfind('}'), ", \"zz\": \"\\u00e9\" ");
    expect(!parse_dspark_config(cfg, c, err) && has(err, "non-ASCII"), "refuses a non-ASCII escape: " + err);
}

}  // namespace

int main() {
    test_select();
    test_greedy();
    test_sampling();
    test_union();
    test_kv();
    test_csv();
    test_dspark_config();
    test_dspark_refusals();
    test_csv_locale();
    test_more();
    test_unicode();
    std::printf("generic_spec_test: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
