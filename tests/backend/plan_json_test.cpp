// tests/backend/plan_json_test.cpp - the dry-run answer of a start on the chosen backend (backend/plan_json.hpp): one JSON object with the keys the card listing's answer has, read the
// way the bench, the quality suite and the server read it, from the backend's device, with no card listing at all.
#include "basalt/backend/plan_json.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdio>
#include <string>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                                      \
    do {                                                                              \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// a string field of the answer, or the mark of a field that is not there
static std::string json_string(const basalt::core::Json& j, const char* k) {
    const basalt::core::Json* m = j.get(k);
    return m != nullptr && m->is_string() ? m->s : std::string("<missing>");
}

// the facts of the answer: the fields the card listing's answer has
static void the_answer_names_the_facts(const BackendChoice& c, const PlanFacts& f) {
    const std::string text = plan_json(c, f);
    basalt::core::Json j;
    std::string err;
    CHECK(basalt::core::parse_json(text.data(), text.size(), j, err));
    if (!err.empty()) std::printf("parse: %s\n%s\n", err.c_str(), text.c_str());
    CHECK(json_string(j, "arch") == "qwen4exp" && json_string(j, "model") == "Qwen4-35B-A3B \"test\"" && json_string(j, "community_kv") == "fp16");
    CHECK(json_string(j, "quality_flags") == "--spec 5 --resident-experts" && json_string(j, "quality_window") == "0");
    CHECK(json_string(j, "devices") == "vulkan:0" && json_string(j, "error").empty() && json_string(j, "mode").empty());
    const basalt::core::Json* kv = j.get("kv");
    CHECK(kv != nullptr && kv->get("supported") != nullptr && kv->get("supported")->items.size() == 1 && kv->get("supported")->items[0].s == "fp16");
    const basalt::core::Json* cards = j.get("cards");
    CHECK(cards != nullptr && cards->items.size() == 1 && cards->items[0].get("name") != nullptr && cards->items[0].get("name")->s == c.device.name);
    CHECK(j.get("visible_count") != nullptr && j.get("visible_count")->i64() == 1 && j.get("max_context") != nullptr && j.get("max_context")->i64() == 8192);
    CHECK(j.get("memory") != nullptr && j.get("memory")->type == basalt::core::Json::Type::Null && json_string(j, "memory_reason") == "a reason");
}

// the bench reads these keys by the text of the answer (plan_field, plan_takes_kv): the same spellings
static void the_answer_spells_the_bench_keys(const BackendChoice& c, const PlanFacts& f) {
    const std::string text = plan_json(c, f);
    CHECK(text.find("\"arch\":\"qwen4exp\"") != std::string::npos && text.find("\"community_kv\":\"fp16\"") != std::string::npos);
    CHECK(text.find("\"quality_flags\":\"--spec 5 --resident-experts\"") != std::string::npos && text.find("\"quality_window\":\"0\"") != std::string::npos);
    CHECK(text.find("\"supported\":[\"fp16\"") != std::string::npos);
}

// the verify window: a number the user gave, and null where the start itself will choose it (the server then names none)
static void the_answer_leaves_the_spec_to_the_start(const BackendChoice& c, PlanFacts f) {
    const std::string text = plan_json(c, f);
    CHECK(text.find("\"spec\":0,") != std::string::npos);
    f.spec = kSpecAtStart;
    CHECK(plan_json(c, f).find("\"spec\":null,") != std::string::npos);
}

// a refused choice: the reasons in "error", no card
static void a_refused_choice_is_named(const PlanFacts& f) {
    BackendChoice refused;
    refused.error = "backend vulkan: no device";
    const std::string bad = plan_json(refused, f);
    basalt::core::Json jb;
    std::string err;
    CHECK(basalt::core::parse_json(bad.data(), bad.size(), jb, err));
    CHECK(jb.get("error") != nullptr && jb.get("error")->s == refused.error && jb.get("cards") != nullptr && jb.get("cards")->items.empty());
    CHECK(jb.get("visible_count") != nullptr && jb.get("visible_count")->i64() == 0);
}

// a start with no model (a listing alone): the card and no model keys
static void a_start_without_a_model(const BackendChoice& c) {
    PlanFacts none;
    const std::string bare = plan_json(c, none);
    basalt::core::Json jn;
    std::string err;
    CHECK(basalt::core::parse_json(bare.data(), bare.size(), jn, err) && jn.get("arch") == nullptr && jn.get("devices") != nullptr);
}

int main() {
    BackendChoice c;
    c.name = "vulkan";
    c.device.index = 0;
    c.device.name = "llvmpipe (LLVM 19.1.7, 128 bits)";
    c.log = {"vulkan: chosen", "cuda: skipped: no device"};
    PlanFacts f;
    f.arch = "qwen4exp";
    f.model = "Qwen4-35B-A3B \"test\"";
    f.community_kv = "fp16";
    f.quality_flags = "--spec 5 --resident-experts";
    f.quality_window = 0;
    f.spec = 0;
    f.max_context = 8192;
    f.kv_json = "{\"supported\":[\"fp16\"],\"default\":\"fp16\",\"experimental\":[]}";
    f.memory_json = "null,\"memory_reason\":\"a reason\"";
    the_answer_names_the_facts(c, f);
    the_answer_spells_the_bench_keys(c, f);
    the_answer_leaves_the_spec_to_the_start(c, f);
    a_refused_choice_is_named(f);
    a_start_without_a_model(c);
    std::printf(g_fail == 0 ? "plan_json_test: ok\n" : "plan_json_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
