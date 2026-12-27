// tests/backend/list_command_test.cpp - what `--list-backends` does with `--model`, `--device` and `--backend-allow-unpaired`: the words are
// read, every backend is probed, and the listing says what each can run of the model and what `auto` would pick for it. Stub probes.
#include "basalt/backend/list.hpp"
#include "basalt/backend/policy.hpp"

#include "plain_test.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::backend;


static DeviceDesc card(int index, const char* name, const char* uuid, const char* pci) {
    DeviceDesc d = plain_card(index, name, uuid, pci);
    d.kind = DeviceKind::Discrete;
    d.caps.total_bytes = 24ull << 30;
    return d;
}

static ProbeReport report(const char* name, std::vector<DeviceDesc> devices, std::vector<std::string> missing, ProbeLevel level) {
    ProbeReport r;
    r.name = name;
    r.devices = std::move(devices);
    r.state = level == ProbeLevel::Full ? ProbeState::Available : ProbeState::NotProbed;
    r.ops.total = 17;
    r.ops.implemented = 17 - (int) missing.size();
    r.ops.missing = std::move(missing);
    r.formats = {"f32", "f16", "q8_0", "i32"};
    return r;
}

// what the listing reads: the two cards, the two backends, the probe that answers for them, and the host
struct Listing {
    std::vector<DeviceDesc> cuda_cards, vulkan_cards;
    std::vector<BackendEntry> entries;
    ProbeFn probe;
    HostFacts host;
};

static ProbeReport probe_for(const std::vector<DeviceDesc>& cuda_cards, const std::vector<DeviceDesc>& vulkan_cards, const std::string& name, ProbeLevel level) {
    if (name == "cuda") return report("cuda", cuda_cards, {"rope", "attention", "kv_write", "sample"}, level);
    std::vector<DeviceDesc> v = vulkan_cards;
    v[0].index = 0;
    v[1].index = 1;
    return report("vulkan", v, {}, level);
}

static Listing the_listing() {
    Listing l;
    l.cuda_cards = {card(0, "card A", "abc12300000000000000000000000001", "0000:03:00.0"), card(1, "card B", "abc12399999999999999999999999992", "0000:0a:00.0")};
    l.vulkan_cards = {l.cuda_cards[1], l.cuda_cards[0]};
    l.entries = {{"cuda", nullptr}, {"vulkan", nullptr}};
    l.probe = [cuda = l.cuda_cards, vulkan = l.vulkan_cards](const std::string& name, int, ProbeLevel level) {
        return probe_for(cuda, vulkan, name, level);
    };
    l.host.physical_cores = 8;
    l.host.isa = "avx2";
    return l;
}

// the words
static void the_words_are_read() {
    ListRequest r;
    std::string err;
    CHECK(parse_list_args({}, r, err) && r.model.empty() && r.device.empty() && !r.allow_unpaired);
    CHECK(parse_list_args({"--model", "toy-q8", "--device", "0a:00.0", "--backend-allow-unpaired"}, r, err) && r.model == "toy-q8" && r.device == "0a:00.0" && r.allow_unpaired);
    CHECK(!parse_list_args({"--model"}, r, err) && has(err, "--model needs"));
    CHECK(!parse_list_args({"--frobnicate"}, r, err) && has(err, "--frobnicate"));
}

// a model that CUDA lacks the ops of: the lines, and auto picks Vulkan on the same card
static void the_lines_of_a_model(const Listing& l) {
    ListRequest r;
    r.model = "toy-q8";
    r.device = "abc123999";
    int code = -1;
    const std::string text = list_backends_report(r, l.entries, l.probe, default_policy(), l.host, code);
    CHECK_MSG(code == 0, "exit %d", code);
    CHECK_MSG(has(text, "devices:\n  cuda 0: card A") && has(text, "vulkan 0: card B"), "%s", text.c_str());
    CHECK(has(text, "workload toy-q8:\n  cuda: cannot run toy-q8: missing ops: rope, attention, kv_write, sample\n  vulkan: runs toy-q8\n") || has(text, "workload toy-q8:\n  cuda: cannot run toy-q8: missing ops: rope, kv_write, attention\n  vulkan: runs toy-q8\n"));
    CHECK_MSG(has(text, "auto would pick: vulkan (card B)"), "%s", text.c_str());
}

// no model: no workload section, and auto keeps the first backend
static void without_a_model(const Listing& l) {
    ListRequest r;
    int code = -1;
    const std::string text = list_backends_report(r, l.entries, l.probe, default_policy(), l.host, code);
    CHECK(code == 0 && !has(text, "workload ") && has(text, "auto would pick: cuda (card A)"));
}

// a refused request: an unknown model, an ambiguous device word
static void a_refused_request(const Listing& l) {
    ListRequest r;
    r.model = "no-such";
    int code = -1;
    std::string text = list_backends_report(r, l.entries, l.probe, default_policy(), l.host, code);
    CHECK(code == 2 && text.rfind("--model: ", 0) == 0 && has(text, "no workload named 'no-such'") && has(text, "toy-q8"));
    r = ListRequest{};
    r.device = "abc123";
    text = list_backends_report(r, l.entries, l.probe, default_policy(), l.host, code);
    CHECK(code == 2 && text.rfind("--device: ", 0) == 0 && has(text, "matches 2 devices"));
}

int main() {
    const Listing l = the_listing();
    the_words_are_read();
    the_lines_of_a_model(l);
    without_a_model(l);
    a_refused_request(l);
    if (g_fail == 0) std::printf("list_command_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
