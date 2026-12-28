// tests/offload/expert_group_vulkan_test.cpp - the card's routed experts grouped by expert: MoeHandoff with HandoffConfig::group_experts runs each expert's gate/up and down ONCE over all
// of its rows (the FP4/MXFP8 banked ops decode each weight once an expert, the STQ chain runs over a batch of rows), against the same hand-off with group_experts off, which runs a chain
// a pair as before. The two must give the same BITS: a row's reduction keeps its own order whoever shares the weights.
//
// The shape is Qwen4's (256 experts, 8 routed a row) at small widths, with every expert on the card (the grouping is the card's part), and rows = 1 (a decode step: 8 different experts,
// nothing to group) and 16 (a window: the routes share a pool of 12 experts, so one expert has up to 16 rows, more than one job when the group is capped at 3 rows). Per case:
//   - the output rows of the grouped runs (group of 16, group of 3 rows, which makes several jobs for an expert) are bit-identical to the per-pair run's;
//   - the dispatches and copies each run made, counted by the device where it makes them (VulkanDevice::dispatch_commands, copy_commands), printed per layer;
//   - the time of each run on this device (lavapipe: a CI stand-in, correctness runs, never performance).
// A falsifier: a group that takes the next expert's rows under its own weights (HandoffConfig::wrong_group_for_test) gives other rows, so the comparison can fail.
// Argument: fp4 (NVFP4 and MXFP8), stq, or big (Qwen4's real widths, NVFP4 and STQ, timing only: not a ctest).
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/offload/host_experts.hpp"
#include "basalt/offload/moe_handoff.hpp"
#include "basalt/platform/clock.hpp"
#include "mxfp8_blobs.hpp"
#include "nvfp4_blobs.hpp"
#include "stq_blobs.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;

namespace {

constexpr int kExperts = 256, kTop = 8, kPool = 12;   // Qwen4's routed experts and the pool a window's rows share

struct Layer {
    ExpertFormat fmt = ExpertFormat::Nvfp4;
    int n_embd = 128, n_ff = 128;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<int> types;       // STQ: each expert's type
    uint64_t blob_bytes = 0;      // FP4: the one blob size
};

/// `stq_pattern` 0: the rates of stqblob::type_at (eight rates in turn). 1: Qwen-like, three rates (types 203, 204, 205 in turn) and ONE expert, number 3, at a rate no other has (type 192).
Layer make_layer(ExpertFormat fmt, int n_embd, int n_ff, int stq_pattern = 0) {
    Layer l;
    l.fmt = fmt;
    l.n_embd = n_embd;
    l.n_ff = n_ff;
    cpu::NativeFmt f;
    std::string err;
    if (fmt != ExpertFormat::Stq) {
        const int t = fmt == ExpertFormat::Nvfp4 ? GGML_TYPE_NVFP4 : GGML_TYPE_MXFP8;
        if (!cpu::native_fmt(t, t, n_embd, n_ff, f, err, 0.0f)) { std::printf("FAIL native_fmt: %s\n", err.c_str()); ++g_fail; return l; }
        l.blob_bytes = f.bytes;
    }
    for (int e = 0; e < kExperts; ++e) {
        if (fmt == ExpertFormat::Stq) {
            l.types.push_back(stq_pattern == 0 ? stqblob::type_at(0, e) : e == 3 ? 192 : 203 + e % 3);
            l.blobs.push_back(stqblob::make_blob(l.types.back(), n_embd, n_ff, 5000 + (uint32_t) e));
        } else if (fmt == ExpertFormat::Nvfp4) {
            l.blobs.push_back(nvfp4::make_blob(f, 5000 + (uint32_t) e));
        } else {
            l.blobs.push_back(mxfp8::make_blob(f, 5000 + (uint32_t) e));
        }
    }
    return l;
}

/// The router's logits for `rows` rows: row r prefers the experts (r + i) % kPool for i < kTop, in a descending order, so a window's rows share the pool's experts and the top-8 of a row is exact.
std::vector<float> make_logits(int rows) {
    std::vector<float> lg((size_t) rows * kExperts, -10.0f);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < kTop; ++i) lg[(size_t) r * kExperts + (size_t) ((r + i) % kPool)] = 5.0f - 0.25f * (float) i;
    return lg;
}

struct Run {
    bool ok = true;
    std::string why;
    std::vector<float> out;
    uint64_t dispatches = 0, copies = 0, submits = 0, sem_waits = 0;
    double ms = 0;
};

struct Mode {
    const char* name;
    bool grouped;
    int group_max;
    bool wrong = false;
    bool batch = true;        // STQ: one dispatch an op across all the layer's experts (the default); false: a chain a job
    bool wrong_rate = false;  // STQ batch: each pair reads the NEXT pair's rate
    bool cmd_batch = false;   // Device::set_batching: the layer's commands gathered into batches, a submit for each
    bool device = false;      // HandoffConfig::device_routing: every expert is on the card, so the device builds the experts' tables and no host waits in the layer
};

Run run_mode(VulkanDevice& dev, off::ExpertHomes& homes, off::ExpertStream& stream, const Layer& l, const Mode& m, int rows, const std::vector<float>& x, const std::vector<float>& logits) {
    Run r;
    off::HandoffConfig cfg;
    cfg.rows_max = 16;
    cfg.k = kTop;
    cfg.n_embd = l.n_embd;
    cfg.n_ff = l.n_ff;
    cfg.n_expert = kExperts;
    cfg.fmt = l.fmt;
    cfg.blob_bytes = l.blob_bytes;
    cfg.expert_types = l.types;
    cfg.group_experts = m.grouped;
    cfg.group_max = m.group_max;
    cfg.wrong_group_for_test = m.wrong;
    cfg.batch_experts = m.batch;
    cfg.wrong_rate_for_test = m.wrong_rate;
    cfg.device_routing = m.device;
    off::MoeHandoff handoff(dev, homes, stream, cfg);
    Outcome o = handoff.open();
    if (!o.ok) { r.ok = false; r.why = o.why; return r; }
    Span sx = upload_floats(dev, x), slg = upload_floats(dev, logits);
    off::HostHooks hooks;   // every expert is on the card: the host has no pairs
    // the host's path rounds the rows to Q8_0 as the engine's CPU kernels do before the card reads them (FP4 and MXFP8: HostExperts' quantise); the device-routed path rounds them with the device's
    // quantize_q8_0, and the two must be the same bits. STQ reads the rows as they are.
    std::unique_ptr<off::HostExperts> rounder;
    if (l.fmt != ExpertFormat::Stq) {
        off::HostExpertsSpec hs;
        hs.fmt = l.fmt;
        hs.n_embd = l.n_embd;
        hs.n_ff = l.n_ff;
        hs.rows_max = 16;
        hs.workers = 1;
        rounder = std::make_unique<off::HostExperts>(stream, hs);
        const Outcome ro = rounder->open();
        if (!ro.ok) { r.ok = false; r.why = "the rounding hook: " + ro.why; return r; }
        hooks.quantise = rounder->hooks().quantise;
    }
    if (m.cmd_batch) {
        const Outcome bo = dev.set_batching(true);
        if (!bo.ok) { r.ok = false; r.why = bo.why; return r; }
    }
    double best = 1e30;
    for (int rep = 0; rep < 4 && r.ok; ++rep) {   // the first is a warm-up (pipelines, first touches)
        const uint64_t d0 = dev.dispatch_commands(), c0 = dev.copy_commands(), s0 = dev.submit_count(), w0 = dev.semaphore_waits();
        const auto t0 = std::chrono::steady_clock::now();
        o = handoff.begin(0, slg, sx, rows);
        if (o.ok) o = handoff.serve(0, hooks);
        if (o.ok) o = handoff.finish();
        const uint64_t w1 = dev.semaphore_waits();   // the waits of the layer itself, before the one that reads its result
        if (o.ok) o = dev.sync();                    // the layer's result is needed: with commands in batches this is the submit of what is gathered
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!o.ok) { r.ok = false; r.why = o.why; break; }
        if (rep > 0) best = std::min(best, ms);
        r.dispatches = dev.dispatch_commands() - d0;
        r.copies = dev.copy_commands() - c0;
        r.submits = dev.submit_count() - s0;
        r.sem_waits = w1 - w0;
    }
    if (r.ok) {
        Span out = handoff.output();
        out.count = (uint64_t) rows * l.n_embd;
        r.out = download_floats(dev, out);
    }
    r.ms = best;
    if (m.cmd_batch) (void) dev.set_batching(false);
    dev.free(sx.buf);
    dev.free(slg.buf);
    return r;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

// the cases of one layer over every expert on the card, for one number of rows and one router: the runs the checks read, and the checks
struct CaseRun {
    const char* name;
    const Layer& l;
    VulkanDevice& dev;
    off::ExpertHomes& homes;
    off::ExpertStream& stream;
    bool timing_only;
    int rows = 0;
    bool tied = false;
    std::vector<float> x, logits;
    Run a, b, c, d, d3;   // per pair, a chain a job (at 16 rows and at 3), batched across the experts (at 16 rows and at 3)

    CaseRun(const char* case_name, const Layer& layer, VulkanDevice& device, off::ExpertHomes& expert_homes, off::ExpertStream& expert_stream, bool timing)
        : name(case_name), l(layer), dev(device), homes(expert_homes), stream(expert_stream), timing_only(timing) {}

    Run run(const Mode& m) { return run_mode(dev, homes, stream, l, m, rows, x, logits); }
    const char* plural() const { return rows == 1 ? "" : "s"; }

    void run_basic();
    void check_command_batches();
    void check_device_routing(const Run& e2);
    bool print_timings() const;
    void check_bits_and_dispatches();
    void check_stq_chains();
    bool run_pair(const Mode& m1, const Mode& m2, Run& r1, Run& r2);
    void check_falsifier(const Mode& mode, const char* ran, const char* says, const char* left_alone);
    void check_wrong_rate();
    void check_wrong_group();
    void check_case();
};

void CaseRun::run_basic() {
    const Mode per_pair{"per pair", false, 16}, grouped{"a chain a job", true, 16, false, false}, capped{"a chain a job, 3 rows a job", true, 3, false, false},
        batched{"batched", true, 16}, batched3{"batched, 3 rows a job", true, 3};
    a = run(per_pair);
    b = run(grouped);
    c = run(capped);
    d = run(batched);
    d3 = run(batched3);
}

// two runs of the case, both of which must have worked
bool CaseRun::run_pair(const Mode& m1, const Mode& m2, Run& r1, Run& r2) {
    r1 = run(m1);
    r2 = run(m2);
    CHECK_MSG(r1.ok && r2.ok, "%s T=%d: %s | %s", name, rows, r1.why.c_str(), r2.why.c_str());
    return r1.ok && r2.ok;
}

// the layer's commands gathered into batches (Device::set_batching), on the pairs' own path and on the grouped and batched paths: the same bits, a submit for each batch
void CaseRun::check_command_batches() {
    const Mode cb_pair{"per pair, commands in batches", false, 16, false, true, false, true}, cb_batched{"batched, commands in batches", true, 16, false, true, false, true};
    Run e1, e2;
    if (!run_pair(cb_pair, cb_batched, e1, e2)) return;
    std::printf("%s, %d row%s: submits a layer, one by one -> commands in batches: per pair %llu -> %llu, batched experts %llu -> %llu\n", name, rows, plural(),
                (unsigned long long) a.submits, (unsigned long long) e1.submits, (unsigned long long) d.submits, (unsigned long long) e2.submits);
    CHECK_MSG(same_bits(a.out, e1.out) && same_bits(a.out, e2.out), "%s T=%d: the layer with its commands in batches is not the one-by-one layer, bit for bit", name, rows);
    CHECK_MSG(e1.submits < a.submits || a.submits <= 3, "%s T=%d: batching the commands did not cut the submits (%llu against %llu)", name, rows, (unsigned long long) e1.submits,
              (unsigned long long) a.submits);
    CHECK_MSG(e2.submits <= 4 && e1.submits <= 4, "%s T=%d: a layer with every expert on the card should be a few submits batched (%llu, %llu)", name, rows,
              (unsigned long long) e1.submits, (unsigned long long) e2.submits);
    CHECK_MSG(e1.sem_waits == 1, "%s T=%d: the host-routed layer of the per-pair path waits for the router's event, once (%llu)", name, rows, (unsigned long long) e1.sem_waits);
    check_device_routing(e2);
}

// ROUTING ON THE DEVICE: the router's choices sorted, cut into jobs and laid out in the experts' tables by the device, the experts and the combine queued right behind the router, so a
// layer is one submit and no host wait; the same bits as the host's path at the job sizes of 16 and 3 (a different cut, the same sums)
void CaseRun::check_device_routing(const Run& e2) {
    const Mode dr{"device routing", true, 16, false, true, false, true, true}, dr3{"device routing, 3 rows a job", true, 3, false, true, false, true, true};
    Run g1, g3;
    if (!run_pair(dr, dr3, g1, g3)) return;
    std::printf("%s, %d row%s: a layer with the host routing (commands in batches): %llu submits, %llu host waits; routed on the device: %llu submits, %llu host waits (3 rows a job: %llu, %llu)\n",
                name, rows, plural(), (unsigned long long) e2.submits, (unsigned long long) e2.sem_waits, (unsigned long long) g1.submits, (unsigned long long) g1.sem_waits,
                (unsigned long long) g3.submits, (unsigned long long) g3.sem_waits);
    CHECK_MSG(same_bits(a.out, g1.out) && same_bits(a.out, g3.out), "%s T=%d: the device-routed layer is not the host-routed one, bit for bit", name, rows);
    CHECK_MSG(g1.submits == 1 && g3.submits == 1, "%s T=%d: a device-routed layer with batched commands is one submit (%llu, %llu)", name, rows, (unsigned long long) g1.submits,
              (unsigned long long) g3.submits);
    CHECK_MSG(g1.sem_waits == 0 && g3.sem_waits == 0, "%s T=%d: a device-routed layer waits for no event (%llu, %llu)", name, rows, (unsigned long long) g1.sem_waits,
              (unsigned long long) g3.sem_waits);
    CHECK_MSG(e2.sem_waits == 1, "%s T=%d: the host-routed layer waits for the router's event, once, and not for its own done event (%llu)", name, rows, (unsigned long long) e2.sem_waits);
}

// false: a run failed, so the checks that read the rows are skipped
bool CaseRun::print_timings() const {
    CHECK_MSG(a.ok && b.ok && c.ok && d.ok && d3.ok, "%s T=%d: %s | %s | %s | %s | %s", name, rows, a.why.c_str(), b.why.c_str(), c.why.c_str(), d.why.c_str(), d3.why.c_str());
    if (!(a.ok && b.ok && c.ok && d.ok && d3.ok)) return false;
    std::printf("%s, %d row%s, %d routed of %d: a layer's card part (dispatches + copies, time), per pair %llu + %llu, %.2f ms; a chain a job %llu + %llu, %.2f ms; "
                "a chain a job at 3 rows %llu + %llu, %.2f ms; batched across the experts %llu + %llu, %.2f ms; batched at 3 rows a job %llu + %llu, %.2f ms (lavapipe: a CI stand-in)\n",
                name, rows, plural(), kTop, kExperts, (unsigned long long) a.dispatches, (unsigned long long) a.copies, a.ms, (unsigned long long) b.dispatches,
                (unsigned long long) b.copies, b.ms, (unsigned long long) c.dispatches, (unsigned long long) c.copies, c.ms, (unsigned long long) d.dispatches,
                (unsigned long long) d.copies, d.ms, (unsigned long long) d3.dispatches, (unsigned long long) d3.copies, d3.ms);
    return true;
}

void CaseRun::check_bits_and_dispatches() {
    CHECK_MSG(a.dispatches > 0, "%s T=%d: the device counted no dispatch", name, rows);
    CHECK_MSG(same_bits(a.out, b.out), "%s T=%d: the grouped rows are not the per-pair rows, bit for bit", name, rows);
    CHECK_MSG(same_bits(a.out, c.out), "%s T=%d: the grouped rows at 3 rows a job are not the per-pair rows, bit for bit", name, rows);
    CHECK_MSG(same_bits(a.out, d.out), "%s T=%d: the batched rows are not the per-pair rows, bit for bit", name, rows);
    CHECK_MSG(same_bits(a.out, d3.out), "%s T=%d: the batched rows at 3 rows a job are not the per-pair rows, bit for bit", name, rows);
    CHECK_MSG(b.dispatches <= a.dispatches && c.dispatches <= a.dispatches, "%s T=%d: grouping made more dispatches (%llu, %llu against %llu)", name, rows, (unsigned long long) b.dispatches,
              (unsigned long long) c.dispatches, (unsigned long long) a.dispatches);
}

void CaseRun::check_stq_chains() {
    // the chain over every expert of the layer at once: the router, seven STQ dispatches (prep gate and up, rows, finish, the SwiGLU, prep, rows, finish) and the combine, whatever the rows;
    // the rows are read and the results written in place, so the only copy is the router's rows to the host
    CHECK_MSG(d.dispatches <= 12 && d3.dispatches <= 12, "%s T=%d: the batched layer made %llu and %llu dispatches, at most 12 (the router, the combine, ten ops) are expected", name, rows,
              (unsigned long long) d.dispatches, (unsigned long long) d3.dispatches);
    CHECK_MSG(d.copies <= 2 && d3.copies <= 2, "%s T=%d: the batched layer made %llu copies; the pairs' rows should be read and written in place", name, rows, (unsigned long long) d.copies);
}

// a falsifier run: with the mode's fault the output rows must differ from the per-pair run's in more than a quarter of the values
void CaseRun::check_falsifier(const Mode& mode, const char* ran, const char* says, const char* left_alone) {
    const Run w = run(mode);
    CHECK_MSG(w.ok, "%s T=%d: %s: %s", name, rows, ran, w.why.c_str());
    if (!w.ok) return;
    size_t differ = 0;
    for (size_t i = 0; i < w.out.size(); ++i) differ += std::memcmp(&w.out[i], &a.out[i], 4) != 0 ? 1 : 0;
    std::printf("falsifier, %s: %zu of %zu output values differ from the per-pair run\n", says, differ, w.out.size());
    CHECK_MSG(differ > w.out.size() / 4, "%s T=%d: %s", name, rows, left_alone);
}

// a pair reading its neighbour's rate decodes another trellis: the rows differ
void CaseRun::check_wrong_rate() {
    check_falsifier(Mode{"wrong rate", true, 16, false, true, true}, "the wrong-rate run", "each pair reading its neighbour's rate", "a pair reading another's rate left the rows alone");
}

void CaseRun::check_wrong_group() {
    check_falsifier(Mode{"wrong group", true, 16, true}, "the falsifier run", "a group that takes the next expert's rows under its own weights", "the wrong group left the rows alone");
}

void CaseRun::check_case() {
    if (tied) std::printf("-- %s, %d row%s, TIED router scores --\n", name, rows, plural());
    run_basic();
    check_command_batches();
    if (!print_timings() || timing_only) return;
    check_bits_and_dispatches();
    if (l.fmt == ExpertFormat::Stq) check_stq_chains();
    if (l.fmt == ExpertFormat::Stq && rows == 16) {   // 12 experts in a window: a chain of ten ops each, against a chain a pair
        CHECK_MSG(b.dispatches * 4 < a.dispatches, "%s T=%d: the grouped chain did not cut the dispatches (%llu against %llu)", name, rows, (unsigned long long) b.dispatches,
                  (unsigned long long) a.dispatches);
        CHECK_MSG(c.dispatches > b.dispatches, "%s T=%d: a 3-row job cap should make more jobs than one 16-row job (%llu against %llu)", name, rows, (unsigned long long) c.dispatches,
                  (unsigned long long) b.dispatches);
    }
    if (l.fmt == ExpertFormat::Stq && !tied) check_wrong_rate();
    if (rows == 16 && !tied) check_wrong_group();   // (tied, the rows all share 8 experts and a job is one expert's: neighbours do not meet)
}

int run_case(const char* name, const Layer& l, bool timing_only) {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    dev.set_lifetime_check(true);
    off::Spec spec;
    spec.n_layers = 1;
    spec.n_expert = kExperts;
    spec.card_slots = kExperts;
    spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(kExperts, kExperts));
    for (const auto& b : l.blobs) spec.expert_bytes.push_back(b.size());
    off::ExpertHomes homes(spec);
    off::ExpertStream stream(dev, homes);
    Outcome o = stream.open();
    if (!o.ok) { std::printf("FAIL: %s: stream: %s\n", name, o.why.c_str()); ++g_fail; return 1; }
    for (int x = 0; x < kExperts; ++x) std::memcpy(stream.ram_ptr(0, x), l.blobs[(size_t) x].data(), l.blobs[(size_t) x].size());
    if (!(o = stream.seed()).ok) { std::printf("FAIL: %s: seed: %s\n", name, o.why.c_str()); ++g_fail; return 1; }

    CaseRun cr(name, l, dev, homes, stream, timing_only);
    for (const int rows : {1, 16}) for (const bool tied : {false, true}) {   // tied: every router score of a row equal, so the top-8 is the router's tie-break and the rows all share the same experts
        cr.rows = rows;
        cr.tied = tied;
        cr.x = random_floats((size_t) rows * l.n_embd, -1.5f, 1.5f, 77 + (uint32_t) rows);
        cr.logits = tied ? std::vector<float>((size_t) rows * kExperts, 1.0f) : make_logits(rows);
        cr.check_case();
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "fp4";
    if (mode == "fp4") {
        run_case("NVFP4", make_layer(ExpertFormat::Nvfp4, 128, 128), false);
        run_case("MXFP8", make_layer(ExpertFormat::Mxfp8, 128, 128), false);
    } else if (mode == "stq") {
        run_case("STQ-Trellis, eight rates", make_layer(ExpertFormat::Stq, 128, 128), false);
        run_case("STQ-Trellis, types 203/204/205 and one expert at 192", make_layer(ExpertFormat::Stq, 128, 128, 1), false);
    } else if (mode == "big") {   // Qwen4-35B-A3B's widths: the time on this device, no assertion
        run_case("NVFP4 at Qwen4's widths", make_layer(ExpertFormat::Nvfp4, 2048, 512), true);
        run_case("STQ-Trellis at Qwen4's widths", make_layer(ExpertFormat::Stq, 2048, 512), true);
    } else {
        std::printf("usage: expert_group_vulkan_test fp4 | stq | big\n");
        return 2;
    }
    return finish("expert_group_vulkan_test");
}
