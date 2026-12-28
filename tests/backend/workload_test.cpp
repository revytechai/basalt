// tests/backend/workload_test.cpp - the choice of a backend for a model: a backend whose probe passes but which lacks an op, a format
// or the memory the model needs is skipped with what is missing in its reason; under auto the next in the policy's order is tried, on
// the SAME physical card; forced, it is an error naming what is missing. Stub probe reports as in policy_test. The blind requests are
// the falsifier: a chooser that ignores the workload would give their answers and fail the aware ones.
#include "basalt/backend/builder.hpp"
#include "basalt/backend/list.hpp"
#include "basalt/backend/policy.hpp"
#include "basalt/backend/workload.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECK_MSG(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static constexpr uint64_t GiB = 1ull << 30;
static const char* kUuidA = "11111111111111111111111111111111";
static const char* kUuidB = "22222222222222222222222222222222";

static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
static bool log_has(const BackendChoice& c, const std::string& part) { for (const std::string& l : c.log) if (has(l, part)) return true; return false; }

static DeviceDesc card(int index, const char* name, const char* uuid, const char* pci, uint64_t total = 24 * GiB) {
    DeviceDesc d;
    d.index = index;
    d.vendor_id = kVendorIdNvidia;
    d.vendor = Vendor::Nvidia;
    d.name = name;
    d.uuid = uuid;
    d.bus_id = pci;
    d.caps.total_bytes = total;
    return d;
}

// a report whose op table lacks the named ops (of the 17), and whose formats are as given
static ProbeReport report(const char* name, std::vector<DeviceDesc> devices, std::vector<std::string> missing, std::vector<std::string> formats) {
    ProbeReport r;
    r.name = name;
    r.state = ProbeState::Available;
    r.devices = std::move(devices);
    r.ops.total = 17;
    r.ops.implemented = 17 - (int) missing.size();
    r.ops.missing = std::move(missing);
    r.formats = std::move(formats);
    return r;
}

static Workload toy(std::vector<std::string> ops, std::vector<std::string> formats = {}, uint64_t bytes = 0) {
    Workload w;
    w.model = "toy";
    w.ops = std::move(ops);
    w.formats = std::move(formats);
    w.device_bytes = bytes;
    return w;
}

// what the cases share: the one card, the formats of a full backend, the two backends' reports, and the workload that needs attention
struct Fixtures {
    std::vector<DeviceDesc> one_card;
    std::vector<std::string> full;
    std::vector<ProbeReport> reports;
    Workload needs_attention;
};

static Fixtures the_fixtures() {
    Fixtures f;
    f.one_card = {card(0, "card A", kUuidA, "0000:03:00.0")};
    f.full = {"f32", "f16", "q8_0"};
    f.reports = {report("cuda", f.one_card, {"rope", "attention", "kv_write"}, {"f32", "f16"}), report("vulkan", f.one_card, {}, f.full)};
    f.needs_attention = toy({"matmul", "rope", "attention"});
    return f;
}

// CUDA is available but lacks the ops of attention; Vulkan on the same card has them
static void the_backend_that_has_the_ops(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    BackendRequest blind;                       // the falsifier: no workload, as a chooser that ignores it would see it
    CHECK(choose_backend(blind, f.reports, table).name == "cuda");
    BackendRequest aware;
    aware.workload = f.needs_attention;
    const BackendChoice c = choose_backend(aware, f.reports, table);
    CHECK_MSG(c.name == "vulkan", "auto chose '%s': %s", c.name.c_str(), c.error.c_str());
    CHECK_MSG(log_has(c, "cuda: skipped, cannot run toy: missing ops: rope, attention"), "the cuda reason is not logged");
    CHECK(log_has(c, "vulkan: chosen"));
}

// both lack an op: a refusal listing both
static void a_refusal_listing_both(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    BackendRequest r;
    r.workload = toy({"matmul", "gated_delta_net"});
    std::vector<ProbeReport> both = f.reports;
    for (ProbeReport& x : both) {
        x.ops.missing.push_back("gated_delta_net");
        --x.ops.implemented;
    }
    const BackendChoice c = choose_backend(r, both, table);
    CHECK(c.name.empty());
    CHECK_MSG(has(c.error, "cuda: cannot run toy: missing ops: gated_delta_net") && has(c.error, "vulkan: cannot run toy: missing ops: gated_delta_net"), "%s", c.error.c_str());
}

// forced: an error naming what is missing, no fallback
static void a_forced_backend_is_an_error(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    BackendRequest r;
    r.want = "cuda";
    r.workload = f.needs_attention;
    const BackendChoice c = choose_backend(r, f.reports, table);
    CHECK(c.name.empty());
    CHECK_MSG(has(c.error, "backend cuda: forced, cannot run toy: missing ops: rope, attention"), "%s", c.error.c_str());
    r.want = "vulkan";
    CHECK(choose_backend(r, f.reports, table).name == "vulkan");
}

// a missing format
static void a_missing_format(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    BackendRequest r;
    r.workload = toy({"matmul"}, {"q8_0"});
    const BackendChoice c = choose_backend(r, f.reports, table);
    CHECK(c.name == "vulkan" && log_has(c, "cuda: skipped, cannot run toy: missing formats: q8_0"));
}

// memory: the model needs 20 GiB; the first card has 8
static void the_memory_a_backend_has(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    const std::vector<DeviceDesc> small = {card(0, "card A", kUuidA, "0000:03:00.0", 8 * GiB)}, big = {card(0, "card A", kUuidA, "0000:03:00.0", 24 * GiB)};
    const std::vector<ProbeReport> r2 = {report("cuda", small, {}, f.full), report("vulkan", big, {}, f.full)};
    BackendRequest r;
    r.workload = toy({}, {}, 20 * GiB);
    const BackendChoice c = choose_backend(r, r2, table);
    CHECK(c.name == "vulkan" && log_has(c, "cuda: skipped, cannot run toy: device memory: needs 20 GiB, has 8 GiB"));
    std::vector<DeviceDesc> budget = big;   // free memory, when the backend says where it comes from, is what counts
    budget[0].caps.free_bytes = 4 * GiB;
    budget[0].caps.free_source = FreeBytesSource::Budget;
    const std::vector<ProbeReport> r3 = {report("cuda", small, {}, f.full), report("vulkan", budget, {}, f.full)};
    CHECK(choose_backend(r, r3, table).name.empty());
}

// the fallback stays on the same physical card: the APIs list two cards in opposite orders, the second card is the one asked for
static void the_fallback_stays_on_the_same_card(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    const std::vector<DeviceDesc> cuda_cards = {card(0, "card A", kUuidA, "0000:03:00.0"), card(1, "card B", kUuidB, "0000:0a:00.0")};
    const std::vector<DeviceDesc> vulkan_cards = {card(0, "card B", kUuidB, "0000:0a:00.0"), card(1, "card A", kUuidA, "0000:03:00.0")};
    const std::vector<ProbeReport> two = {report("cuda", cuda_cards, {"attention"}, f.full), report("vulkan", vulkan_cards, {}, f.full)};
    BackendRequest r;
    r.device = 1;   // card B in the CUDA numbering
    r.workload = toy({"attention"});
    const BackendChoice c = choose_backend(r, two, table);
    CHECK_MSG(c.name == "vulkan" && c.device.name == "card B" && c.device.index == 0, "chose %s %s (index %d)", c.name.c_str(), c.device.name.c_str(), c.device.index);
    CHECK(log_has(c, "same card as cuda 1: card B") && log_has(c, "device uuid"));
    // without a workload nothing falls back: cuda keeps the card it was asked for
    BackendRequest plain;
    plain.device = 1;
    const BackendChoice p = choose_backend(plain, two, table);
    CHECK(p.name == "cuda" && p.device.name == "card B");
}

// an unpaired card: refused unless allowed, and the log says it was by ordinal
static void an_unpaired_card(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    const std::vector<DeviceDesc> no_ids_cuda = {card(0, "card A", "", "")}, no_ids_vulkan = {card(0, "card A", "", "")};
    const std::vector<ProbeReport> unpaired = {report("cuda", no_ids_cuda, {"attention"}, f.full), report("vulkan", no_ids_vulkan, {}, f.full)};
    BackendRequest r;
    r.workload = toy({"attention"});
    const BackendChoice refused = choose_backend(r, unpaired, table);
    CHECK(refused.name.empty());
    CHECK_MSG(has(refused.error, "vulkan: no device pairs with card A of cuda"), "%s", refused.error.c_str());
    r.allow_unpaired = true;
    const BackendChoice allowed = choose_backend(r, unpaired, table);
    CHECK(allowed.name == "vulkan" && log_has(allowed, "unpaired") && log_has(allowed, "by ordinal"));
}

// a backend that could not list any device (CUDA hidden) leaves nothing to pair with: the first card Vulkan lists is the one
static void a_backend_with_no_device(const Fixtures& f) {
    const PolicyTable& table = default_policy();
    ProbeReport gone;
    gone.name = "cuda";
    gone.state = ProbeState::Unavailable;
    gone.reason = "cudaGetDeviceCount: no CUDA-capable device is detected (code 100)";
    const std::vector<ProbeReport> hidden = {gone, report("vulkan", f.one_card, {}, f.full)};
    BackendRequest r;
    r.workload = f.needs_attention;
    const BackendChoice c = choose_backend(r, hidden, table);
    CHECK(c.name == "vulkan" && c.device.name == "card A");
}

// the builder probes on: cuda's full probe passes but it lacks the op, so vulkan is probed too
static void the_builder_probes_on(const Fixtures& f) {
    std::vector<std::string> probed;
    const ProbeFn fn = [&](const std::string& name, int, ProbeLevel level) {
        if (level == ProbeLevel::Full) probed.push_back(name);
        return name == "cuda" ? report("cuda", f.one_card, {"attention"}, {"f32", "f16"}) : report("vulkan", f.one_card, {}, f.full);
    };
    const std::vector<BackendEntry> entries = {{"cuda", nullptr}, {"vulkan", nullptr}};
    const BackendChoice c = BackendBuilder().workload(f.needs_attention).choose(entries, fn);
    CHECK(c.name == "vulkan");
    CHECK(probed == (std::vector<std::string>{"cuda", "vulkan"}));
    probed.clear();
    const BackendChoice blind = BackendBuilder().choose(entries, fn);
    CHECK(blind.name == "cuda" && probed == std::vector<std::string>{"cuda"});   // no workload: it stops at the first that works
}

// --list-backends for a named model: a line per backend
static void the_lines_of_a_named_model(const Fixtures& f) {
    const std::vector<std::string> lines = workload_lines(f.reports, f.needs_attention);
    CHECK(lines.size() == 2);
    if (lines.size() == 2) CHECK(lines[0] == "cuda: cannot run toy: missing ops: rope, attention" && lines[1] == "vulkan: runs toy");
    // two cards, the second one probed: the line is about that one, not about the first
    Workload large;
    large.model = "large";
    large.device_bytes = 4ull << 30;
    DeviceDesc small = f.one_card.front(), big = f.one_card.front();
    small.caps.total_bytes = small.caps.free_bytes = 1ull << 30;
    big.caps.total_bytes = big.caps.free_bytes = 8ull << 30;
    ProbeReport two = report("vulkan", {small, big}, {}, f.full);
    two.probed_device = 1;
    CHECK(workload_lines({two}, large) == std::vector<std::string>{"vulkan: runs large"});
    CHECK(workload_lines({two}, large, 0).front().find("cannot run large: device memory") != std::string::npos);
    large.device_bytes = UINT64_MAX;   // the largest number is a size like any other: rounding it does not wrap to 0
    CHECK(workload_lines({two}, large).front().find("needs 17179869184 GiB") != std::string::npos);
}

// the workloads a model is known by
static void the_known_workloads(const Fixtures& f) {
    Workload w;
    std::string err;
    CHECK(workload_named("toy-q8", w, err) && w.model == "toy-q8" && !w.ops.empty() && !w.formats.empty());
    bool known_ops = true;
    for (const std::string& op : w.ops) known_ops = known_ops && std::find(op_table_names().begin(), op_table_names().end(), op) != op_table_names().end();
    CHECK(known_ops);   // a workload names ops the table has
    CHECK(workload_named("toy", w, err) && workload_named("dense-lite", w, err));
    CHECK(!workload_named("no-such-model", w, err) && has(err, "toy-q8") && has(err, "dense-lite") && has(err, "no-such-model"));
    // the Vulkan op table of the later passes is enough for the second toy: all its ops are in the table
    Workload q8;
    workload_named("toy-q8", q8, err);
    ProbeReport full;
    full.name = "vulkan";
    full.state = ProbeState::Available;
    full.ops.total = 17;
    full.ops.implemented = 17;
    full.formats = {"f32", "f16", "q8_0", "i32"};
    CHECK_MSG(workload_unmet(q8, full, f.one_card[0]).empty(), "%s", workload_unmet(q8, full, f.one_card[0]).c_str());
}

// the check itself
static void the_check_itself(const Fixtures& f) {
    CHECK(workload_unmet(Workload{}, f.reports[0], f.one_card[0]).empty());
    CHECK(workload_unmet(toy({"rope"}, {"q8_0"}), f.reports[0], f.one_card[0]) == "missing ops: rope; missing formats: q8_0");
}

int main() {
    const Fixtures f = the_fixtures();
    the_backend_that_has_the_ops(f);
    a_refusal_listing_both(f);
    a_forced_backend_is_an_error(f);
    a_missing_format(f);
    the_memory_a_backend_has(f);
    the_fallback_stays_on_the_same_card(f);
    an_unpaired_card(f);
    a_backend_with_no_device(f);
    the_builder_probes_on(f);
    the_lines_of_a_named_model(f);
    the_known_workloads(f);
    the_check_itself(f);
    if (g_fail == 0) std::printf("workload_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
