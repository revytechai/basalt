// tests/offload/model_run.cpp - runs Qwen4-35B-A3B's pack through the Vulkan adapter (models::qwen4a3b::VulkanModel); not a test, the command the on-device run uses on the real pack.
//   model_run PACK --plan                                 the memory the options ask for and the workload, from the pack alone (no device); exit 1 when the pack is refused
//   model_run PACK [--device N] [--card-slots K] [--layer-budget-mib M] [--ring-slots S] [--max-cells C] [--binding-range-mib R | --binding-range-kib R] [--ple-io direct|ram|auto]
//                  (--tokens-file F | --tokens a,b,c) [--max-new N] [--logits FILE]
//   model_run PACK ... (--tokens-file F) [--prompt-len L] --prefill-chunk 16 --window-cost 1,2,4,6,8,12,16 [--windows W] [--window-profile]   what a window of n rows costs: after the prompt of L ids, W windows (default 8) of n
//                                                          real tokens each through one layer pass with EVERY row's logits and pick read back (n = 1 is a decode step with its logits); the wall time of each,
//                                                          median / min / max, per row, and with --window-profile one more window of each size between profile_begin and profile_end: the table of where the time goes by op
//                                                          with --rewind-windows 1 a window of 2 rows or more can be taken back, as one that holds drafts (1: the state changes places; 2: it is
//                                                          copied before each), and with --keep K all but its first K rows are: what that costs inside the windows' own batches
//                                                          with --hidden-layers 19,23,27,31,35 the pass also keeps those layers' output for a drafter (VulkanOptions::hidden_layers): what that costs
//   model_run PACK ... --routes FILE                      also write the routed experts of every step and layer, a line each (the prompt is then read token by token)
//   model_run PACK ... --dump-ops N [--ops-file F]        also write every op's output of step N (0-based over the prompt then the generated tokens; the step that
//                                                          makes generated token K is step prompt_len + K - 1) to F (default ops-step<N>.bin), with each op's norm
//   model_run --compare-ops A B                           (no pack, no device) the ops of two such files: per op both norms, the largest difference, the first
//                                                          element whose bits differ; the first op that differs is named: that is where two runs part
//   --serialize                                            a diagnostic: idle the device after each stage of a step and each op of the card's experts; a result that
//                                                          changes with it has a missing dependency, one that does not has an arithmetic difference
//   --no-batch                                             submit every command on its own, as before the step recorder (Device::set_batching): batching is on by default and the bits are the same
//   --flush-layers N                                       submit the decode step in pieces of N layers instead of one submit (the GPU starts after the first piece is recorded): the same bits
//   --host-steps N                                   after the prompt (--prompt-len), N unprofiled decode steps, one HOSTSTEP line: the wall time of a step and where the HOST's part of it went
//                                                          (the n-gram rows, the uploads, recording the layers, the head, the wait and readback); the GPU's own time is --profile's
//   --fusion                                               run the fused ops (hc_read's norms and scale+silu, the shared expert's tail) instead of the several dispatches: the same bits; OFF by default until a GB10 has measured it
//   --expert-kernel plain|auto|fp16|tile                  the NVFP4 experts' kernel (default plain). fp16: cooperative matrices, other last bits than plain; refused, with the reason, where it cannot
//                                                          run. auto: fp16 where it can run, else plain, and the `kernels:` line says why. tile: not built yet, refused. The `ran:` lines say what ran
//   --expert-one-token                                     the coded experts of ONE TOKEN: a workgroup reads a row's whole weight in one round trip, where the fp16 kernel walks the
//                                                          values in steps of 128. A decode step only (one activation row), and not bit for bit the other kernels' (the error against double is no larger)
//   --int8-matrix                                          the int8 head's whole-number product on int8 cooperative matrices: the activations are rounded to int8 a token (as
//                                                          --dense-act w8a8 does) and the sum of a row and a token is an int32 on the matrices. The plain form's bits, bit for bit
//   --batch-host-routed                                   batch the decode step too when some experts are on the host (default: that step submits one command at a time, measured faster)
//   --no-device-routing                                    route on the host (two host waits a layer) even with every expert on the card (HandoffConfig::device_routing): the same bits
//   --require-ring                                         refuse (exit 3) when the layer budget leaves every layer resident, so the layer ring is not exercised
//   model_run PACK ... (--tokens-file F) [--prompt-len L] --profile [--profile-steps N]   (with or without --speed) a profile of N decode steps (default 4) after the prompt of L ids: per op
//                                                          (a shader's name, or "copy") the count, the GPU time between timestamps written around each dispatch and copy, and its share of the
//                                                          step; the GPU's busy time against the step's wall time and the time it sat idle between commands; and the host's side: queue submits,
//                                                          fence and semaphore waits, readbacks, the time in dispatch(), vkQueueSubmit and the waits (tests/offload/profile_table.hpp); one PROFILE line
//   --pipeline-stats                                       a diagnostic: the driver's own statistics of every kernel (registers, local memory, stack, shared memory, binary size), one line each on stderr when
//                                                          its pipeline is made, so only of the kernels the run uses; with any mode, no command is added; tools/pipeline_stats.py LOG --profile FILE reads them
//   model_run PACK ... (--tokens-file F) --speed RUNS [--warmup W] [--prompt-len L] [--max-new G]   the timed protocol (tests/offload/speed_bench.hpp): a warm-up of W steps (default 16), then RUNS
//                                                          timed runs, each from a reset sequence: the first L ids of the prompt (the whole file by default) one step each (with --prefill-chunk T, 2 to 16:
//                                                          T rows to a layer pass, the batched prefill), then G generated tokens
//                                                          greedily; prints each run's prefill and decode tokens/s, their median / min / max, whether every run made the same tokens
//                                                          (exit 4 when not), the device's dispatches and copies a step, and the process's peak resident set; one SPEED line to paste
//   model_run PACK ... --steps N --trace-out F [--teacher TRACE]   teacher-forced parity: the prompt, then N steps, each step's logits written to F in the engine's trace
//                                                          format (BGPUTR1, as `basalt --diag-gpu-check --diag-gpu-trace` writes); with --teacher TRACE the token fed after
//                                                          step i is the reference trace's pick i, not this run's own, so both runs read the same text
//   model_run --compare-raw OPS NAME LAYER F32FILE [SKIP]   (no pack, no device) one op of an ops dump against raw f32 values (the engine's --dump-final-r rows are hc x n_embd f32
//                                                          appended per position: SKIP is the number of floats before the row to read): both norms, the largest difference
//                                                          and the first element that differs
//   model_run PACK ... --stream-file IDS --prompt-len P --steps N --trace-out F [--ppl-out ROWS]   the fixed inputs of tests/parity/qwen4/: the first P ids of the stream are
//                                                          the prompt and the next N its targets, fed as the teacher (no reference trace needed); --ppl-out writes
//                                                          `position TAB target TAB log probability` for each, the form the parity bar reads
//   model_run PACK ... --stream-file IDS --prompt-len P [--steps N] --prefill-chunk T --score-chunks --ppl-out ROWS   the same rows, but every scored position is read IN a chunk of T: what a
//                                                          prompt's own path computes, where the mode above scores single tokens after the prompt. Prints the perplexity.
//   model_run --parity-bar MANIFEST                        (no pack, no device) the parity bar of tests/offload/parity_bar.hpp over the traces and rows the manifest names: PASS or FAIL
//                                                          per clause, exit 1 on any FAIL, 2 when an input is unreadable
//   model_run --detail-trace REF RUN STEP                  (no pack, no device) one step looked at closely: the fitted line run = a * reference + b over the log probabilities
//                                                          (a SCALE or a shift), the KL left once it is taken out, the probability on the special and padding ids (from 248044
//                                                          up), and both top-10 lists
//   model_run --compare-traces REF RUN [--kl-threshold X]  (no pack, no device) per step the KL divergence of RUN from REF, top-1 agreement and the largest logit difference,
//                                                          then the mean and largest KL and the first step above the threshold (default 0.01 nats); reads the engine's traces too
// Prints the startup lines (the placement, the memory) and then the generated token ids, one line, greedy (the device's argmax). With --logits, the last step's logits as f32.
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "basalt/platform/clock.hpp"
#include "parity_bar.hpp"
#include "profile_table.hpp"
#include "speed_bench.hpp"
#include "window_cost.hpp"
#include "trace_compare.hpp"
#include "checked_write.hpp"
#include "vulkan_test.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <cmath>
#include <cstring>

// the shape of the pack it takes; tests/offload/model_run_small_test.cpp builds this file for the tests' small model
#ifndef MODEL_RUN_PROFILE
#define MODEL_RUN_PROFILE off::kQwen4A3b
#endif

using namespace vkt;
namespace q4 = basalt::models::qwen4a3b;
namespace off = basalt::offload;
namespace backend = basalt::backend;

namespace {
constexpr const char* kExpertKernelNames[] = {"plain", "auto", "fp16", "tile"};   // in the order of backend::ExpertKernel
bool parse_expert_kernel(const std::string& name, backend::ExpertKernel& out) {
    for (int i = 0; i < 4; ++i)
        if (name == kExpertKernelNames[i]) { out = (backend::ExpertKernel) i; return true; }
    return false;
}

bool parse_ids(const std::string& text, std::vector<int>& out) {
    std::string cur;
    for (char c : text + ",") {
        if (c == ',' || c == ' ' || c == '\n' || c == '\r' || c == '\t') {
            if (!cur.empty()) { out.push_back(std::atoi(cur.c_str())); cur.clear(); }
        } else if (c >= '0' && c <= '9') cur += c;
        else return false;
    }
    return !out.empty();
}
}  // namespace

// ---- the per-op dump: a file of {name, layer, n, n floats} records
bool write_ops(const std::string& file, int step, const std::vector<q4::TracedOp>& ops, std::string& why) {
    return write_checked(file, [&](std::ofstream& f) {
        const char magic[8] = {'B', 'O', 'P', 'S', '1', 0, 0, 0};
        f.write(magic, 8);
        const int32_t st = step;
        const uint32_t count = (uint32_t) ops.size();
        f.write((const char*) &st, 4);
        f.write((const char*) &count, 4);
        for (const q4::TracedOp& o : ops) {
            const uint32_t len = (uint32_t) o.name.size(), n = (uint32_t) o.values.size();
            const int32_t layer = o.layer;
            f.write((const char*) &len, 4);
            f.write(o.name.data(), len);
            f.write((const char*) &layer, 4);
            f.write((const char*) &n, 4);
            f.write((const char*) o.values.data(), (std::streamsize) n * 4);
        }
    }, why);
}

// The dump read back: the counts are the file's own, so they are bounded by what is left of it: a file that claims more than it holds is refused before anything is allocated.
bool read_ops(const std::string& file, int& step, std::vector<q4::TracedOp>& ops) {
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    const std::streamoff size = f.tellg();
    f.seekg(0);
    const auto left = [&f, size]() { const std::streamoff at = f.tellg(); return at < 0 ? std::streamoff(0) : size - at; };
    char magic[8];
    uint32_t count = 0;
    if (size < 16 || !f.read(magic, 8) || std::memcmp(magic, "BOPS1", 5) != 0 || !f.read((char*) &step, 4) || !f.read((char*) &count, 4)) return false;
    if ((uint64_t) count > (uint64_t) left() / 12) return false;   // every record takes at least 12 bytes
    ops.resize(count);
    for (q4::TracedOp& o : ops) {
        uint32_t len = 0, n = 0;
        int32_t layer = 0;
        if (!f.read((char*) &len, 4) || len > 256 || (uint64_t) len + 8 > (uint64_t) left()) return false;
        o.name.resize(len);
        if (!f.read(&o.name[0], len) || !f.read((char*) &layer, 4) || !f.read((char*) &n, 4)) return false;
        if ((uint64_t) n * 4 > (uint64_t) left()) return false;   // the values must be in the file
        o.layer = layer;
        o.values.resize(n);
        if (n && !f.read((char*) o.values.data(), (std::streamsize) n * 4)) return false;
    }
    return true;
}

double l2(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += (double) x * x;
    return std::sqrt(s);
}

// the two files side by side: returns 0 when every op is bit-identical, else 1
int compare_ops(const std::string& a_file, const std::string& b_file) {
    int sa = 0, sb = 0;
    std::vector<q4::TracedOp> a, b;
    if (!read_ops(a_file, sa, a) || !read_ops(b_file, sb, b)) { std::printf("compare-ops: cannot read %s or %s as an ops dump\n", a_file.c_str(), b_file.c_str()); return 2; }
    std::printf("compare-ops: %s (step %d, %zu ops) against %s (step %d, %zu ops)\n", a_file.c_str(), sa, a.size(), b_file.c_str(), sb, b.size());
    if (a.size() != b.size()) { std::printf("compare-ops: %s holds %zu ops and %s holds %zu: they are not the same work\n", a_file.c_str(), a.size(), b_file.c_str(), b.size()); return 1; }
    bool first = true;
    int differing = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const q4::TracedOp &x = a[i], &y = b[i];
        if (x.name != y.name || x.layer != y.layer || x.values.size() != y.values.size()) { std::printf("op %zu: %s (layer %d) against %s (layer %d): not the same op or size\n", i, x.name.c_str(), x.layer, y.name.c_str(), y.layer); return 2; }
        size_t first_bit = SIZE_MAX, n_bits = 0;
        double worst = 0, scale = 1e-30;
        for (size_t k = 0; k < x.values.size(); ++k) {
            scale = std::max(scale, (double) std::fabs(x.values[k]));
            if (std::memcmp(&x.values[k], &y.values[k], 4) != 0) {
                if (first_bit == SIZE_MAX) first_bit = k;
                ++n_bits;
                worst = std::max(worst, (double) std::fabs((double) x.values[k] - (double) y.values[k]));
            }
        }
        std::printf("%-18s layer %2d  n %7zu  |A| %.9g  |B| %.9g  ", x.name.c_str(), x.layer, x.values.size(), l2(x.values), l2(y.values));
        if (n_bits == 0) std::printf("identical\n");
        else {
            ++differing;
            std::printf("DIFFERS at %zu elements, largest %.3g (%.3g of the largest value), first element %zu: %.9g against %.9g%s\n", n_bits, worst, worst / scale, first_bit, x.values[first_bit], y.values[first_bit],
                        first ? "   <- the first op that differs" : "");
            first = false;
        }
    }
    std::printf("%d of %zu ops differ\n", differing, std::min(a.size(), b.size()));
    return differing == 0 ? 0 : 1;
}

int compare_traces(const std::string& ref_file, const std::string& run_file, double threshold) {
    tracecmp::Trace ref, run;
    std::string err;
    if (!tracecmp::read_trace(ref_file, ref, err) || !tracecmp::read_trace(run_file, run, err)) { std::printf("compare-traces: %s\n", err.c_str()); return 2; }
    std::printf("compare-traces: %s (%d steps, vocabulary %lld) against %s (%d steps)\n", ref_file.c_str(), ref.steps(), (long long) ref.n_vocab, run_file.c_str(), run.steps());
    const tracecmp::Summary s = tracecmp::compare(ref, run, threshold);
    std::printf("%s", tracecmp::text(s).c_str());
    return s.why.empty() ? 0 : 2;
}

int compare_raw(const std::string& ops_file, const std::string& name, int layer, const std::string& raw_file, uint64_t skip) {
    int step = 0;
    std::vector<q4::TracedOp> ops;
    if (!read_ops(ops_file, step, ops)) { std::printf("compare-raw: cannot read %s as an ops dump\n", ops_file.c_str()); return 2; }
    const q4::TracedOp* op = nullptr;
    for (const q4::TracedOp& o : ops)
        if (o.name == name && o.layer == layer) op = &o;
    if (op == nullptr) { std::printf("compare-raw: the dump has no op %s of layer %d\n", name.c_str(), layer); return 2; }
    std::ifstream f(raw_file, std::ios::binary);
    std::vector<float> raw(op->values.size());
    f.seekg((std::streamoff) (skip * 4));
    if (!f.read((char*) raw.data(), (std::streamsize) raw.size() * 4)) { std::printf("compare-raw: %s holds fewer than %llu + %zu floats\n", raw_file.c_str(), (unsigned long long) skip, raw.size()); return 2; }
    size_t first = SIZE_MAX, n_diff = 0;
    double worst = 0, scale = 1e-30;
    for (size_t k = 0; k < raw.size(); ++k) {
        scale = std::max(scale, (double) std::fabs(raw[k]));
        if (std::memcmp(&raw[k], &op->values[k], 4) != 0) {
            if (first == SIZE_MAX) first = k;
            ++n_diff;
            worst = std::max(worst, (double) std::fabs((double) raw[k] - (double) op->values[k]));
        }
    }
    std::printf("%s layer %d, %zu values: |dump| %.9g |raw| %.9g; %zu differ, largest %.3g (%.3g of the largest value)", name.c_str(), layer, raw.size(), l2(op->values), l2(raw), n_diff, worst, worst / scale);
    if (first != SIZE_MAX) std::printf(", first element %zu: %.9g against %.9g", first, (double) op->values[first], (double) raw[first]);
    std::printf("\n");
    return n_diff == 0 ? 0 : 1;
}

/// The device this run is on, in every mode, on stdout: the Vulkan layer's own "vulkan: device ..." lines go to stderr, which a script may drop, and a run that silently moved to another device
/// (a software one, after the driver refused an open) must be told from one on the card by this line.
static void print_device_line(const DeviceDesc& used) {
    const std::string kind = used.kind == DeviceKind::Cpu ? "cpu (software) device" : std::string(device_kind_name(used.kind)) + " GPU";
    std::printf("model_run device: %s, %s, driver %s\n", used.name.c_str(), kind.c_str(), used.driver.empty() ? "unknown" : used.driver.c_str());
    std::fflush(stdout);
}

namespace {

// the command line as read: the option values and the prompt
struct Cli {
    std::string path;
    q4::VulkanOptions opt;
    bool score_chunks = false;   // --score-chunks: the stream's positions scored from the rows of chunks
    bool plan_only = false, require_ring = false, profile = false, window_profile = false, print_args = false, pipeline_stats = false;
    int device_index = 0, max_new = 64, dump_step = -1, steps = -1, prompt_len = 0;
    int speed_runs = 0, speed_warmup = 16, profile_steps = 4, profile_events = 4096, host_steps = 0, window_count = 8, sync_timeout_s = 0;   // sync_timeout_s 0: the device's own (10 s); a chunk of 16 rows on a CPU device can run longer between two syncs
    std::string trace_out, teacher_file, stream_file, ppl_out, ops_file, routes_file, logits_file, prompt_logits_file;
    int window_keep = -1;   // the rows of a timed window that stay, the others are taken back; -1: all
    std::vector<int> window_sizes, prompt;
    Cli() { opt.max_cells = 4096; }
};

// the run: the command line, the device and the model, and what the phases hand one another
struct Run {
    explicit Run(Cli& cli) : c(cli) {}
    Cli& c;
    Env e;
    std::string err;
    q4::MemoryReport mem;
    q4::VulkanModel* model = nullptr;
    int speed_exit = 0;
};

// the arguments from the third on, one at a time
struct ArgCursor {
    int argc;
    char** argv;
    int i = 2;
    const char* missing = nullptr;   // the option whose value is not there: it is named in the refusal
    const char* next() {
        if (i + 1 >= argc || argv[i + 1][0] == '\0') { missing = argv[i]; return ""; }
        return argv[++i];
    }
};

// the sizes of the run: what the plan and the cache are asked for: 0 when `a` is not one of them, 1 taken, 2 refused (said)
int parse_sizing(Cli& c, ArgCursor& args, const std::string& a) {
    if (a == "--plan") c.plan_only = true;
    else if (a == "--device") c.device_index = std::atoi(args.next());
    else if (a == "--card-slots") c.opt.expert_card_slots = std::atoi(args.next());
    else if (a == "--layer-budget-mib") c.opt.layer_budget_bytes = (uint64_t) std::atoll(args.next()) << 20;
    else if (a == "--ring-slots") c.opt.ring_slots = std::atoi(args.next());
    else if (a == "--max-cells") c.opt.max_cells = std::atoi(args.next());
    else if (a == "--binding-range-kib") c.opt.binding_range_bytes = (uint64_t) std::atoll(args.next()) << 10;   // a small range to force the cache into banks on a run
    else if (a == "--allocation-limit-mib") c.opt.allocation_limit_bytes = (uint64_t) std::atoll(args.next()) << 20;   // with --plan: the device's one-allocation limit (NVIDIA: 4094 MiB)
    else if (a == "--binding-range-mib") c.opt.binding_range_bytes = (uint64_t) std::atoll(args.next()) << 20;   // with --plan: the device's maxStorageBufferRange to plan the cache banks for (lavapipe 128, many drivers 4096)
    else if (a == "--prefill-chunk") c.opt.prefill_chunk = std::atoi(args.next());
    else if (a == "--expert-rows") c.opt.expert_rows = std::atoi(args.next());   // NVFP4 experts: 4 or 8 weight rows a workgroup (0: the plain kernel); the same bits
    else if (a == "--dense-min-rows") c.opt.dense_tokens_min_rows = std::max(2, std::atoi(args.next()));   // with --dense-tokens16: the least rows of a matvec that take the 16-tokens form (default 64: prompt chunks of 64 and more; never a decode step or a drafting window); 2 for an A/B at every window
    else if (a == "--kernels-off") c.opt.kernels_off = args.next();   // a diagnostic: turn kernel forms off by the names of backend::KernelChoices' fields, comma separated, or "all" (the device's default forms are on without any option)
    else if (a == "--flush-layers") c.opt.flush_layers = std::max(0, std::atoi(args.next()));   // submit the decode step in pieces of this many layers (0: one submit); the same bits
    else return 0;
    return 1;
}

// the on/off forms of the run (the kernels and the batching): each an A/B of the same build: 0 when `a` is not one of them, 1 taken, 2 refused (said)
int parse_flags(Cli& c, ArgCursor&, const std::string& a) {
    if (a == "--no-batch") c.opt.batch_commands = false;   // submit every command on its own, as before the step recorder (for an A/B of the same build)
    else if (a == "--fusion") c.opt.fusion = true;   // the fused forms of ops that were several dispatches (an A/B of the same build; the same bits; off by default until measured)
    else if (a == "--batch-host-routed") c.opt.batch_host_routed = true;   // batch the decode step even with experts on the host (default: that step is one command a submit)
    else if (a == "--no-device-routing") c.opt.device_routing = false;   // the host builds the experts' tables, two host waits a layer (for an A/B of the same build)
    else if (a == "--dense-rows4") c.opt.dense_rows = true;                  // the BF16 matvec four rows a workgroup; the same bits
    else if (a == "--dense-tokens16") c.opt.dense_tokens = true;             // the dense matvecs and the int8 head of a window with a workgroup a (row, 16 tokens): a weight read once for the window; the same bits. Measured: a gain from 128 rows, a loss at 16 and at 2 to 8 rows: for whole blocks of 16 from a measured size on, not for a drafting window
    else if (a == "--dense-matrix") c.opt.dense_matrix = true;               // the dense int8, FP8 and BF16 products of a window on fp16 cooperative matrices: the activations are coded into fp16 values and a scale a token; not the plain form's bits, but a token's bits do not depend on the window's other tokens
    else if (a == "--int8-matrix") c.opt.int8_matrix = true;                // the int8 head's whole-number product on int8 cooperative matrices: the activations are rounded to int8 a token and the sum is an int32 on the matrices; the plain form's bits, bit for bit
    else if (a == "--route-rank") c.opt.route_rank = true;                   // the router's top-k by rank instead of k barrier passes; the same experts and weights
    else if (a == "--act-lanes") c.opt.act_lanes = true;                     // the experts' activation rounding with a lane an element; the same bits
    else if (a == "--argmax-split")c.opt.argmax_split = true;               // the pick over the vocabulary in two stages on many workgroups; the same token
    else if (a == "--ple-late")c.opt.ple_late = true;                       // the n-gram rows are read while the first layers run on the device (the step is submitted up to the n-gram block); the same bits
    else if (a == "--overlap")c.opt.hazard_barriers = true;                 // a command is ordered after the ones before it only where it conflicts with them (per-buffer barriers); the same bits
    else if (a == "--attend-lanes") c.opt.attend_lanes = true;              // decode attention with a lane a (cell, query head) where the device takes the workgroup; the same bits
    else if (a == "--shuffle-tree") c.opt.shuffle_tree = true;               // the reduction tree through subgroup shuffles where the device's subgroups are always 32 wide (else the shared-memory tree); the same bits
    else if (a == "--expert-one-token") c.opt.expert_one_token = true;       // the coded experts of one token: a workgroup reads a row's whole weight in one round trip; a decode step only, and not bit for bit the other kernels'
    else if (a == "--serialize") c.opt.serialize = true;
    else return 0;
    return 1;
}

// the formats of a few activations and of the n-gram rows: 0 when `a` is not one of them, 1 taken, 2 refused (said)
int parse_formats(Cli& c, ArgCursor& args, const std::string& a) {
    if (a == "--hc-act") { const std::string v = args.next(); if (v == "e4m3") c.opt.hc_act_e4m3 = true; else if (v != "f32") { std::fprintf(stderr, "model_run: --hc-act is f32 (the default) or e4m3\n"); return 2; } }
    else if (a == "--dense-act") { const std::string v = args.next(); c.opt.dense_act_w8a8 = v != "f32"; c.opt.dense_act_min_rows = v == "prompt" ? q4::VulkanOptions::kPromptRows : 1; if (v != "f32" && v != "w8a8" && v != "prompt") { std::fprintf(stderr, "model_run: --dense-act is f32 (the default), w8a8 or prompt (w8a8 in chunks of 32 rows and more)\n"); return 2; } }
    else if (a == "--expert-act") { const std::string v = args.next(); if (v == "f16") c.opt.expert_act_f16 = true; else if (v != "q8") { std::fprintf(stderr, "model_run: --expert-act is q8 (the default) or f16\n"); return 2; } }
    else if (a == "--expert-kernel") { if (!parse_expert_kernel(args.next(), c.opt.expert_kernel)) { std::fprintf(stderr, "model_run: --expert-kernel is plain (the default), auto, fp16 or tile\n"); return 2; } }
    else if (a == "--ple-io") { const std::string v = args.next(); if (v == "ram") c.opt.ple_io = off::PleIo::Ram; else if (v == "direct") c.opt.ple_io = off::PleIo::Direct; else if (v == "auto") c.opt.ple_io = off::PleIo::Auto; else { std::fprintf(stderr, "model_run: --ple-io is direct, ram or auto\n"); return 2; } }
    else return 0;
    return 1;
}

// which measurement the run is, and its counts: 0 when `a` is not one of them, 1 taken, 2 refused (said)
int parse_modes(Cli& c, ArgCursor& args, const std::string& a) {
    if (a == "--dump-ops") c.dump_step = std::atoi(args.next());
    else if (a == "--ops-file") c.ops_file = args.next();
    else if (a == "--routes") c.routes_file = args.next();   // the experts of every step and layer, best first: "ROUTE step layer e e e e e e e e"
    else if (a == "--require-ring") c.require_ring = true;
    else if (a == "--speed") c.speed_runs = std::atoi(args.next());
    else if (a == "--profile") c.profile = true;
    else if (a == "--pipeline-stats") c.pipeline_stats = true;
    else if (a == "--window-cost") { if (!parse_ids(args.next(), c.window_sizes)) { std::fprintf(stderr, "model_run: --window-cost takes comma-separated window sizes\n"); return 2; } }
    else if (a == "--windows") c.window_count = std::max(1, std::atoi(args.next()));
    else if (a == "--rewind-windows") c.opt.rewind_windows = std::max(0, std::atoi(args.next()));
    else if (a == "--keep") c.window_keep = std::max(0, std::atoi(args.next()));
    else if (a == "--window-profile") c.window_profile = true;
    else if (a == "--profile-steps") c.profile_steps = std::max(1, std::atoi(args.next()));
    else if (a == "--host-steps") c.host_steps = std::max(1, std::atoi(args.next()));   // N unprofiled decode steps after the prompt, and where the HOST's time of each went (one HOSTSTEP line)
    else if (a == "--profile-events") c.profile_events = std::max(1, std::atoi(args.next()));   // the commands one step may time (default 4096; the Qwen4 step makes about 2100)
    else if (a == "--warmup") c.speed_warmup = std::atoi(args.next());
    else if (a == "--prompt-len") c.prompt_len = std::atoi(args.next());   // ONE option: the speed mode's prompt length (0: the whole prompt) and the stream-file mode's (2 or more)
    else if (a == "--steps") c.steps = std::atoi(args.next());
    else return 0;
    return 1;
}

// the files the run reads and writes, the prompt, and the one option that only prints: 0 when `a` is not one of them, 1 taken, 2 refused (said)
int parse_files(Cli& c, ArgCursor& args, const std::string& a) {
    if (a == "--max-new") c.max_new = std::atoi(args.next());
    else if (a == "--hidden-layers") { if (!parse_ids(args.next(), c.opt.hidden_layers)) { std::fprintf(stderr, "model_run: --hidden-layers takes comma-separated layers\n"); return 2; } }
    else if (a == "--trace-out") c.trace_out = args.next();
    else if (a == "--stream-file") c.stream_file = args.next();
    else if (a == "--ppl-out") c.ppl_out = args.next();
    else if (a == "--score-chunks") c.score_chunks = true;
    else if (a == "--teacher") c.teacher_file = args.next();
    else if (a == "--logits") c.logits_file = args.next();
    else if (a == "--prompt-logits") c.prompt_logits_file = args.next();
    else if (a == "--sync-timeout-s") c.sync_timeout_s = std::atoi(args.next());
    else if (a == "--tokens") { if (!parse_ids(args.next(), c.prompt)) { std::fprintf(stderr, "model_run: --tokens takes comma-separated ids\n"); return 2; } }
    else if (a == "--tokens-file") {
                std::ifstream in(args.next());
                std::stringstream ss;
                ss << in.rdbuf();
                if (!parse_ids(ss.str(), c.prompt)) { std::fprintf(stderr, "model_run: the token file holds no ids (or something that is not one)\n"); return 2; }
            }
    else if (a == "--print-args") c.print_args = true;   // the arguments as read, then exit before anything is opened (no pack, no device): what a test of the command line looks at
    else return 0;
    return 1;
}

// every option of the command line into `c`; 0, or the exit code of a refused one
int parse_command_line(int argc, char** argv, Cli& c) {
    ArgCursor args{argc, argv};
    for (; args.i < argc; ++args.i) {
        const std::string a = argv[args.i];
        int taken = 0;
        for (int (*group)(Cli&, ArgCursor&, const std::string&) : {parse_sizing, parse_flags, parse_formats, parse_modes, parse_files}) {
            taken = group(c, args, a);
            if (taken != 0) break;
        }
        if (taken == 2) return 2;
        if (taken == 0) { std::fprintf(stderr, "model_run: unknown argument %s\n", a.c_str()); return 2; }
        if (args.missing != nullptr) { std::fprintf(stderr, "model_run: %s needs a value\n", args.missing); return 2; }
    }
    return 0;
}

// the commands that need neither a pack nor a device: -1 when argv is none of them
int utility_command(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--parity-bar") {
        std::string err;
        const std::vector<parity::Clause> cs = parity::run_manifest(argv[2], err);
        if (!err.empty()) { std::printf("parity-bar: %s\n", err.c_str()); return 2; }
        bool ok = false;
        std::printf("%s", parity::text_of(cs, ok).c_str());
        return ok ? 0 : 1;
    }
    if ((argc == 6 || argc == 7) && std::string(argv[1]) == "--compare-raw") return compare_raw(argv[2], argv[3], std::atoi(argv[4]), argv[5], argc == 7 ? (uint64_t) std::atoll(argv[6]) : 0);
    if (argc == 5 && std::string(argv[1]) == "--detail-trace") {   // --detail-trace REF RUN STEP: one step looked at closely
        tracecmp::Trace ref, run;
        std::string err;
        if (!tracecmp::read_trace(argv[2], ref, err) || !tracecmp::read_trace(argv[3], run, err)) { std::printf("detail-trace: %s\n", err.c_str()); return 2; }
        const int step = std::atoi(argv[4]);
        const tracecmp::Detail d = tracecmp::detail(ref, run, step, 248044, 10);
        std::printf("%s", tracecmp::text(d, step).c_str());
        return d.why.empty() ? 0 : 2;
    }
    return -1;
}

int comparison_command(int argc, char** argv) {
    if ((argc == 4 || argc == 6) && std::string(argv[1]) == "--compare-traces")
        return compare_traces(argv[2], argv[3], argc == 6 && std::string(argv[4]) == "--kl-threshold" ? std::atof(argv[5]) : 0.01);
    if (argc == 4 && std::string(argv[1]) == "--compare-ops") return compare_ops(argv[2], argv[3]);
    return -1;
}

// the pack, what it asks of the device, and the workload: REFUSED lines and exit 1 when the pack or the options are refused; 0 to go on (--plan stops after it: exit 0 through `done`)
int plan_phase(Run& rt, bool& done) {
    Cli& c = rt.c;
    off::Pack pack;
        if (!off::read_pack(c.path, MODEL_RUN_PROFILE, pack, rt.err)) { std::printf("REFUSED: %s\n", rt.err.c_str()); return 1; }
        const std::string why = q4::refusal(pack);
        if (!why.empty()) { std::printf("REFUSED: %s\n", why.c_str()); return 1; }
        if (!q4::plan_memory(pack, c.opt, rt.mem, rt.err)) { std::printf("REFUSED: %s\n", rt.err.c_str()); return 1; }
        const backend::Workload wl = q4::workload_of(pack, c.opt);
        std::printf("workload: %zu ops, formats", wl.ops.size());
        for (const std::string& f : wl.formats) std::printf(" %s", f.c_str());
        std::printf(", device bytes %llu\nmemory: %s\n", (unsigned long long) wl.device_bytes, rt.mem.text().c_str());
        {
            std::string rope;
            if (!q4::rope_description(c.path, MODEL_RUN_PROFILE, c.opt, rope, rt.err)) { std::printf("REFUSED: %s\n", rt.err.c_str()); return 1; }
            std::printf("%s\n", rope.c_str());   // YaRN here would rotate every position, and the first on-device comparison ran without it
        }
        if (c.plan_only) { done = true; return 0; }
    return 0;
}

// enumerate the devices and open the one asked for
int open_device(Run& rt) {
    Cli& c = rt.c;
    Env& e = rt.e;
        std::vector<DeviceDesc> devices;
        e.backend->set_pipeline_statistics(c.pipeline_stats);
        Outcome o = e.backend->enumerate(devices);
        if (!o.ok) { std::printf("NO DEVICE: %s\n", o.why.c_str()); return 1; }
        for (size_t i = 0; i < devices.size(); ++i) std::printf("device %zu: %s (%s)\n", i, devices[i].name.c_str(), device_kind_name(devices[i].kind));
        o = e.backend->open_vulkan(c.device_index, e.dev);
        if (!o.ok) { std::printf("NO DEVICE: %s\n", o.why.c_str()); return 1; }
        print_device_line(e.dev->desc());
    return 0;
}

// the model: open it, and refuse a --require-ring run that leaves every layer resident
int open_model_phase(Run& rt) {
    Cli& c = rt.c;
    Env& e = rt.e;
    q4::VulkanModel& model = *rt.model;
    std::string& err = rt.err;
    const q4::MemoryReport& mem = rt.mem;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.open(*e.dev, MODEL_RUN_PROFILE, c.path, c.opt, err)) { std::printf("REFUSED: %s\n", err.c_str()); return 1; }
    std::printf("loaded in %.1f s\n%s", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), model.startup().c_str());
    if (c.require_ring && model.memory().ring_slots == 0) {
        std::printf("REFUSED: --require-ring, and the layer budget leaves all %d layers resident (%s): the ring would not be exercised; give --layer-budget-mib less than the resident total\n", model.memory().resident_layers,
                    mem.text().c_str());
        return 3;
    }
    return 0;
}

// the window sizes against the options: a window of n rows needs --prefill-chunk of n or more and room for the warm-up and the timed windows in --max-cells
int check_window_sizes(const Cli& c, int plen) {
    if (plen < 1 || plen > (int) c.prompt.size()) { std::printf("model_run: --prompt-len %d asks for more ids than the prompt holds (%zu)\n", plen, c.prompt.size()); return 2; }
    for (const int n : c.window_sizes) {
        if (n < 1 || n > c.opt.prefill_chunk) { std::printf("model_run: window of %d rows: --prefill-chunk must be at least %d (it is %d)\n", n, n, c.opt.prefill_chunk); return 2; }
        if (plen + (c.window_count + windowcost::kWarmup + 2) * n > c.opt.max_cells) {
            std::printf("model_run: window of %d rows: %d + %d positions do not fit --max-cells %d\n", n, plen, (c.window_count + windowcost::kWarmup + 2) * n, c.opt.max_cells);
            return 2;
        }
    }
    return 0;
}

// the rows of a window whose pick is not the largest of its logits (the first on a tie): the rows read back are real
int bad_picks(const std::vector<float>& logits, const std::vector<int>& picks, int rows, int V) {
    int bad = 0;
    for (int row = 0; row < rows; ++row) {   // the pick of each row is the largest of its logits (the first on a tie): the rows read back are real
        const float* l = logits.data() + (size_t) row * (size_t) V;
        int best = 0;
        for (int v = 1; v < V; ++v) if (l[v] > l[best]) best = v;
        bad += best != picks[(size_t) row];
    }
    return bad;
}

using WindowFn = std::function<bool(int, std::string&)>;

// one more window of n rows between the device's profile_begin and profile_end: the table of its GPU time and the WINDOW_PROFILE line; 0, or 1 when it failed
int profile_window(Run& rt, const WindowFn& window, int n, std::string& why) {
    Cli& c = rt.c;
    Env& e = rt.e;
    Outcome po = e.dev->profile_begin((uint32_t) c.profile_events);
    if (!po.ok) { std::printf("FAILED: %s\n", po.why.c_str()); return 1; }
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = window(n, why);
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    VulkanDevice::ProfReport rep;
    po = e.dev->profile_end(rep);
    if (!ok || !po.ok) { std::printf("FAILED in the profiled window of %d rows: %s\n", n, ok ? po.why.c_str() : why.c_str()); return 1; }
    std::vector<profiletab::Sample> all;
    for (const auto& smp : rep.samples) all.push_back({smp.label, smp.gpu_ns});
    profiletab::Counters ct;
    ct.submits = rep.submits; ct.dispatches = rep.dispatches; ct.copies = rep.copies; ct.fence_waits = rep.fence_waits; ct.sem_waits = rep.sem_waits; ct.readbacks = rep.readbacks;
    ct.host_dispatch_ms = rep.host_dispatch_ms; ct.host_submit_ms = rep.host_submit_ms; ct.host_wait_ms = rep.host_wait_ms; ct.host_readback_ms = rep.host_readback_ms; ct.gpu_gap_ms = rep.gpu_gap_ms;
    if (rep.dropped != 0) std::printf("note: %llu commands of the window were past the timestamp pool's room (--profile-events): counted, not timed\n", (unsigned long long) rep.dropped);
    const profiletab::Table tab = profiletab::make_table(all, ct, wall, 1);
    std::printf("profile of one window of %d rows (%d dispatches, %d copies); GPU time per op between timestamps:\n%s", n, (int) ct.dispatches, (int) ct.copies, tab.text.c_str());
    std::printf("WINDOW_PROFILE vulkan n=%d wall_ms=%.2f gpu_busy_ms=%.2f busy_pct=%.1f gpu_idle_gap_ms=%.2f dispatches=%.0f copies=%.0f readbacks=%.0f host_dispatch_ms=%.2f host_wait_ms=%.2f host_readback_ms=%.2f\n",
                n, tab.step_ms, tab.gpu_busy_ms, tab.busy_pct, tab.gap_ms, (double) ct.dispatches, (double) ct.copies, (double) ct.readbacks, ct.host_dispatch_ms, ct.host_wait_ms, ct.host_readback_ms);
    return 0;
}

// what a window of n rows costs: every row's logits and pick read back (the verify window of a drafted decode)
int window_cost_mode(Run& rt) {
    Cli& c = rt.c;
    q4::VulkanModel& model = *rt.model;
    const int plen = c.prompt_len > 0 ? c.prompt_len : (int) c.prompt.size();
    if (const int rc = check_window_sizes(c, plen); rc != 0) return rc;
    const int V = model.vocab();
    std::printf("window cost: prompt %d ids, %d windows a size (after %d warm-up windows), every row's logits [n][%d] and pick read back; wall ms a window\n", plen, c.window_count, windowcost::kWarmup, V);
    int next_id = 0;
    std::vector<float> logits;
    std::vector<int> picks;
    int bad_rows = 0, rows_checked = 0;
    const auto window = [&](int n, std::string& why) -> bool {
        std::vector<int32_t> tok((size_t) n);
        for (int i = 0; i < n; ++i) tok[(size_t) i] = c.prompt[(size_t) (next_id++ % (int) c.prompt.size())];
        if (n == 1) {
            int g = 0;
            if (!model.step(tok[0], &logits, g, why)) return false;
            picks.assign(1, g);
            return true;
        }
        model.arm_rewind(c.opt.rewind_windows > 0);   // as a window that holds drafts
        const bool ran = model.step_batch(tok.data(), n, q4::HeadRows::All, &logits, &picks, why);
        model.arm_rewind(false);
        if (!ran || c.opt.rewind_windows == 0 || c.window_keep < 0 || c.window_keep >= n) return ran;
        return model.rewind_to(model.position() - n + c.window_keep, why);   // its commands go with the next window's
    };
    const auto prepare = [&](int, std::string& why) -> bool {
        if (!model.reset(why)) return false;
        std::vector<int32_t> ids(c.prompt.begin(), c.prompt.begin() + plen);
        int pick = 0;
        return model.prefill(ids.data(), plen, nullptr, pick, why);
    };
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const windowcost::Result r = windowcost::run(c.window_sizes, c.window_count, prepare, window, now);
    if (!r.ok) { std::printf("FAILED: %s\n", r.why.c_str()); return 1; }
    for (const windowcost::Size& sz : r.sizes) {
        // the sequence is at the end of the timed windows of this size only for the last size: check and profile a fresh window of each size on its own prepared sequence
        std::string why;
        if (!prepare(sz.n, why) || !window(sz.n, why)) { std::printf("FAILED preparing the checked window of %d rows: %s\n", sz.n, why.c_str()); return 1; }
        const int bad = bad_picks(logits, picks, sz.n, V);
        rows_checked += sz.n;
        bad_rows += bad;
        std::printf("%s rows_checked=%d pick_not_argmax=%d\n", windowcost::line(sz).c_str(), sz.n, bad);
        if (!c.window_profile) continue;
        if (const int rc = profile_window(rt, window, sz.n, why); rc != 0) return rc;
    }
    std::printf("window cost: %d rows checked against their logits, %d picks that are not the largest\n", rows_checked, bad_rows);
    return bad_rows == 0 ? 0 : 1;
}

// the timed protocol: a warm-up, then --speed timed runs of (the prompt, --max-new generated tokens), each from a reset sequence
int speed_mode(Run& rt) {
    Cli& c = rt.c;
    Env& e = rt.e;
    q4::VulkanModel& model = *rt.model;
    speed::Params sp;
    sp.prompt_len = c.prompt_len > 0 ? c.prompt_len : (int) c.prompt.size();
    sp.gen = c.max_new;
    sp.runs = c.speed_runs;
    sp.warmup = c.speed_warmup;
    const auto step = [&](int token, int& pick, std::string& why) { return model.step(token, nullptr, pick, why); };
    const auto reset = [&](std::string& why) { return model.reset(why); };
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const uint64_t d0 = e.dev->dispatch_commands(), c0 = e.dev->copy_commands();
    sp.chunk = c.opt.prefill_chunk;
    const auto prefill = [&](const int* toks, int n, int& pick, std::string& why) {
        std::vector<int32_t> ids(toks, toks + n);
        return model.prefill(ids.data(), n, nullptr, pick, why);
    };
    const speed::Result r = speed::run(c.prompt, sp, step, reset, now, prefill);
    const uint64_t dispatches = e.dev->dispatch_commands() - d0, copies = e.dev->copy_commands() - c0;
    if (!r.ok) { std::printf("FAILED in the timed protocol: %s\n", r.why.c_str()); return 1; }
    const int layers = (int) model.pack().profile->n_layers;
    const double total_steps = (double) r.warmup_steps + (double) r.runs.size() * ((double) sp.prompt_len + (double) sp.gen - 1.0);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    const double peak_rss_mib = (double) ru.ru_maxrss / 1024.0;   // kilobytes on Linux and FreeBSD
    std::printf("speed: %zu timed runs after a warm-up of %d steps; prompt %d tokens (%s), %d generated, greedy\n", r.runs.size(),
                r.warmup_steps, sp.prompt_len, sp.chunk > 1 ? ("batched prefill, chunks of " + std::to_string(sp.chunk)).c_str() : "read one step each", sp.gen);
    for (size_t i = 0; i < r.runs.size(); ++i)
        std::printf("  run %zu: prefill %.3f s (%.2f tok/s), decode %.3f s (%.2f tok/s)\n", i + 1, r.runs[i].prefill_s, r.runs[i].prefill_s > 0 ? sp.prompt_len / r.runs[i].prefill_s : 0.0,
                    r.runs[i].decode_s, r.runs[i].decode_s > 0 && sp.gen > 1 ? (sp.gen - 1) / r.runs[i].decode_s : 0.0);
    std::printf("prefill tok/s: median %.2f, min %.2f, max %.2f\ndecode tok/s: median %.2f, min %.2f, max %.2f\n", r.prefill_tps.median, r.prefill_tps.min, r.prefill_tps.max,
                r.decode_tps.median, r.decode_tps.min, r.decode_tps.max);
    std::printf("tokens identical across the runs: %s\ntokens:", r.same_tokens ? "yes" : "NO");
    for (int t : r.runs[0].tokens) std::printf(" %d", t);
    std::printf("\ndispatches per step %.1f (%.2f a layer over %d layers), copies per step %.1f, over %.0f steps; peak resident set of this process %.0f MiB\n", (double) dispatches / total_steps,
                (double) dispatches / total_steps / layers, layers, (double) copies / total_steps, total_steps, peak_rss_mib);
    std::printf("SPEED vulkan prefill_tps=%.2f/%.2f/%.2f decode_tps=%.2f/%.2f/%.2f (median/min/max) tokens_identical=%d dispatches_per_step=%.1f copies_per_step=%.1f peak_rss_mib=%.0f\n",
                r.prefill_tps.median, r.prefill_tps.min, r.prefill_tps.max, r.decode_tps.median, r.decode_tps.min, r.decode_tps.max, r.same_tokens ? 1 : 0,
                (double) dispatches / total_steps, (double) copies / total_steps, peak_rss_mib);
    return r.same_tokens ? 0 : 4;
}

// resets the model and feeds the prompt (its first --prompt-len ids); 0, or the exit code after the message
int feed_prompt(Run& rt, int& plen, int& pick) {
    Cli& c = rt.c;
    q4::VulkanModel& model = *rt.model;
    std::string& err = rt.err;
    plen = c.prompt_len > 0 ? c.prompt_len : (int) c.prompt.size();
    if (plen < 1 || plen > (int) c.prompt.size()) { std::printf("model_run: --prompt-len %d asks for more ids than the prompt holds (%zu)\n", plen, c.prompt.size()); return 2; }
    if (!model.reset(err)) { std::printf("FAILED: %s\n", err.c_str()); return 1; }
    pick = 0;
    for (int i = 0; i < plen; ++i)
        if (!model.step(c.prompt[(size_t) i], nullptr, pick, err)) { std::printf("FAILED at prompt token %d: %s\n", i, err.c_str()); return 1; }
    return 0;
}

// where the host's time of a decode step goes, with no profiler in the way
int host_steps_mode(Run& rt) {
    Cli& c = rt.c;
    q4::VulkanModel& model = *rt.model;
    std::string& err = rt.err;
    int plen = 0, pick = 0;
    if (const int rc = feed_prompt(rt, plen, pick)) return rc;
    for (int i = 0; i < 4; ++i)   // warm-up
        if (!model.step(pick, nullptr, pick, err)) { std::printf("FAILED at warm-up step %d: %s\n", i, err.c_str()); return 1; }
    const q4::StepTimes s0 = model.step_times();
    const auto t_all = std::chrono::steady_clock::now();
    for (int i = 0; i < c.host_steps; ++i)
        if (!model.step(pick, nullptr, pick, err)) { std::printf("FAILED at decode step %d: %s\n", i, err.c_str()); return 1; }
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all).count();
    const q4::StepTimes s1 = model.step_times();
    const double n = (double) c.host_steps;
    std::printf("HOSTSTEP steps=%d wall_ms=%.3f tok_s=%.2f ple_ms=%.3f upload_ms=%.3f layers_ms=%.3f head_ms=%.3f wait_ms=%.3f total_ms=%.3f lead_ms=%.3f\n", c.host_steps, wall / n, n * 1000.0 / wall, (s1.ple_ms - s0.ple_ms) / n,
                (s1.upload_ms - s0.upload_ms) / n, (s1.layers_ms - s0.layers_ms) / n, (s1.head_ms - s0.head_ms) / n, (s1.wait_ms - s0.wait_ms) / n, (s1.total_ms - s0.total_ms) / n, (s1.lead_ms - s0.lead_ms) / n);
    return 0;
}

// a profile of decode steps: the prompt unprofiled, then --profile-steps decode steps, each between the device's profile_begin and profile_end
int profile_mode(Run& rt) {
    Cli& c = rt.c;
    Env& e = rt.e;
    q4::VulkanModel& model = *rt.model;
    std::string& err = rt.err;
    int plen = 0, pick = 0;
    if (const int rc = feed_prompt(rt, plen, pick)) return rc;
    const VulkanDevice::HostQueuePeak prompt_peak = e.dev->host_queue_peak();   // the prompt's token-by-token steps; the profiled steps add to it below
    std::vector<profiletab::Sample> all;
    profiletab::Counters ct;
    double wall_ms = 0;
    uint64_t barriers_total = 0, unbarriered_total = 0;
    for (int s = 0; s < c.profile_steps; ++s) {
        Outcome po = e.dev->profile_begin((uint32_t) c.profile_events);
        if (!po.ok) { std::printf("FAILED: %s\n", po.why.c_str()); return 1; }
        const auto t_step = std::chrono::steady_clock::now();
        const bool stepped = model.step(pick, nullptr, pick, err);
        wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step).count();
        VulkanDevice::ProfReport rep;
        po = e.dev->profile_end(rep);
        if (!stepped) { std::printf("FAILED at decode step %d: %s\n", s, err.c_str()); return 1; }
        if (!po.ok) { std::printf("FAILED: %s\n", po.why.c_str()); return 1; }
        for (const auto& smp : rep.samples) all.push_back({smp.label, smp.gpu_ns});
        ct.submits += rep.submits;
        ct.dispatches += rep.dispatches;
        ct.copies += rep.copies;
        ct.fence_waits += rep.fence_waits;
        ct.sem_waits += rep.sem_waits;
        ct.readbacks += rep.readbacks;
        ct.host_dispatch_ms += rep.host_dispatch_ms;
        ct.host_submit_ms += rep.host_submit_ms;
        ct.host_wait_ms += rep.host_wait_ms;
        ct.host_readback_ms += rep.host_readback_ms;
        ct.gpu_gap_ms += rep.gpu_gap_ms;
        barriers_total += rep.barriers;
        unbarriered_total += rep.unbarriered;
        if (rep.dropped != 0) std::printf("note: %llu commands of step %d were past the timestamp pool's room: counted, not timed\n", (unsigned long long) rep.dropped, s);
    }
    const profiletab::Table tab = profiletab::make_table(all, ct, wall_ms / c.profile_steps, c.profile_steps);
    std::printf("profile of %d decode steps (positions %d to %d), averaged a step; GPU time from timestamp queries around each dispatch and copy of the compute queue:\n%s", c.profile_steps, plen,
                plen + c.profile_steps - 1, tab.text.c_str());
    std::printf("PROFILE vulkan step_ms=%.2f gpu_busy_ms=%.2f busy_pct=%.1f gpu_idle_gap_ms=%.2f submits_step=%.0f dispatches_step=%.0f copies_step=%.0f fence_waits_step=%.1f sem_waits_step=%.1f "
                "readbacks_step=%.1f host_dispatch_ms=%.2f host_submit_ms=%.2f host_wait_ms=%.2f\n",
                tab.step_ms, tab.gpu_busy_ms, tab.busy_pct, tab.gap_ms, (double) ct.submits / c.profile_steps, (double) ct.dispatches / c.profile_steps, (double) ct.copies / c.profile_steps,
                (double) ct.fence_waits / c.profile_steps, (double) ct.sem_waits / c.profile_steps, (double) ct.readbacks / c.profile_steps, ct.host_dispatch_ms / c.profile_steps,
                ct.host_submit_ms / c.profile_steps, ct.host_wait_ms / c.profile_steps);
    // the most made while a host event was open (one open stretch at a time): what the bound behind an event must clear. After the prompt, and after the profiled steps as well.
    const VulkanDevice::HostQueuePeak& hp = e.dev->host_queue_peak();
    std::printf("HOST_EVENT_QUEUE after_prompt peak_submits=%llu peak_commands=%llu max_events_open=%d; after_steps peak_submits=%llu peak_commands=%llu max_events_open=%d\n",
                (unsigned long long) prompt_peak.submits, (unsigned long long) prompt_peak.commands, prompt_peak.events, (unsigned long long) hp.submits,
                (unsigned long long) hp.commands, hp.events);
    std::printf("BARRIERS vulkan barriers_step=%.1f unbarriered_step=%.1f (pipeline barriers recorded between commands, and commands appended with none before them; hazard barriers %s)\n",
                (double) barriers_total / c.profile_steps, (double) unbarriered_total / c.profile_steps, c.opt.hazard_barriers ? "on" : "off");
    return rt.speed_exit;
}

// --stream-file: the ids of a fixed stream, the first --prompt-len as the prompt and the rest as the targets (the teacher); 0, or 2 when the file or --prompt-len does not fit
int read_stream_file(Cli& c, std::vector<int32_t>& targets) {
    std::ifstream in(c.stream_file);
    std::stringstream ss;
    ss << in.rdbuf();
    std::vector<int> ids;
    if (!parse_ids(ss.str(), ids) || c.prompt_len < 2 || (size_t) c.prompt_len >= ids.size()) { std::printf("model_run: --stream-file needs ids and --prompt-len between 2 and the stream's length - 1\n"); return 2; }
    c.prompt.assign(ids.begin(), ids.begin() + c.prompt_len);
    targets.assign(ids.begin() + c.prompt_len, ids.end());
    return 0;
}

// the log probability of `target` under raw logits (a log-softmax here)
double log_probability(const float* l, size_t vocab, int32_t target) {
    double m = -1e300, z = 0;
    for (size_t v = 0; v < vocab; ++v) m = std::max(m, (double) l[v]);
    for (size_t v = 0; v < vocab; ++v) z += std::exp((double) l[v] - m);
    return (double) l[target] - m - std::log(z);
}

// `position TAB target TAB log probability` of each target under the trace's own logits, the form the parity bar reads
bool write_log_probabilities(const std::string& file, const tracecmp::Trace& trace, const std::vector<int32_t>& tg, size_t prompt_size, std::string& why) {
    return write_checked(file, [&](std::ofstream& rows) {
        const size_t V = (size_t) trace.n_vocab;
        for (int i = 0; i < trace.steps() && (size_t) i < tg.size(); ++i)
            rows << (prompt_size - 1 + (size_t) i) << "\t" << tg[(size_t) i] << "\t" << log_probability(trace.logits.data() + (size_t) i * V, V, tg[(size_t) i]) << "\n";
    }, why);
}

// --score-chunks: the ids before the first scored position go through the prefill, then the rest in chunks whose every row gives its logits
int score_chunks_mode(Run& rt) {
    Cli& c = rt.c;
    q4::VulkanModel& model = *rt.model;
    const int chunk = c.opt.prefill_chunk;
    if (c.stream_file.empty() || c.ppl_out.empty() || chunk < 2) { std::printf("model_run: --score-chunks needs --stream-file, --ppl-out and --prefill-chunk of 2 or more\n"); return 2; }
    std::vector<int32_t> targets;
    if (const int rc = read_stream_file(c, targets); rc != 0) return rc;
    if (c.steps > 0 && (size_t) c.steps < targets.size()) targets.resize((size_t) c.steps);
    std::vector<int32_t> ids(c.prompt.begin(), c.prompt.end());
    ids.insert(ids.end(), targets.begin(), targets.end());
    const size_t first = c.prompt.size() - 1, V = (size_t) model.vocab();   // the row at `first` predicts the first target
    int pick = 0;
    if (!model.prefill(ids.data(), (int) first, nullptr, pick, rt.err)) { std::printf("FAILED in the prompt: %s\n", rt.err.c_str()); return 1; }
    std::ofstream rows(c.ppl_out);
    if (!rows) { std::printf("FAILED: %s: cannot be written\n", c.ppl_out.c_str()); return 1; }
    std::vector<float> logits;
    double sum = 0;
    int chunks = 0;
    for (size_t at = first; at + 1 < ids.size(); at += (size_t) chunk, ++chunks) {
        const int n = (int) std::min<size_t>((size_t) chunk, ids.size() - 1 - at);
        if (!model.step_batch(ids.data() + at, n, q4::HeadRows::All, &logits, nullptr, rt.err)) { std::printf("FAILED in the chunk at %zu: %s\n", at, rt.err.c_str()); return 1; }
        if (logits.size() != (size_t) n * V) { std::printf("FAILED: %zu logits of %d rows\n", logits.size(), n); return 1; }
        for (int r = 0; r < n; ++r) {
            const double lp = log_probability(logits.data() + (size_t) r * V, V, ids[at + (size_t) r + 1]);
            rows << at + (size_t) r << "\t" << ids[at + (size_t) r + 1] << "\t" << lp << "\n";
            sum += lp;
        }
    }
    if (!rows.flush()) { std::printf("FAILED writing %s\n", c.ppl_out.c_str()); return 1; }
    std::printf("SCORED %zu positions read in %d chunks of %d (the last may be shorter), perplexity %.5f\n", targets.size(), chunks, chunk, std::exp(-sum / (double) targets.size()));
    return 0;
}

// What the recorder calls for each id. With `chunked` the prompt goes through the batched prefill, whole, when the recorder comes to its last id: a trace then measures the path a chunked prompt takes.
std::function<bool(int, std::vector<float>*, int&, std::string&)> trace_step(Run& rt, bool chunked) {
    return [&rt, chunked, fed = size_t{0}](int token, std::vector<float>* logits, int& pick, std::string& e) mutable {
        const std::vector<int>& prompt = rt.c.prompt;
        if (!chunked || fed >= prompt.size()) return rt.model->step(token, logits, pick, e);
        if (++fed < prompt.size()) return true;
        const std::vector<int32_t> ids(prompt.begin(), prompt.end());
        return rt.model->prefill(ids.data(), (int) ids.size(), logits, pick, e);
    };
}

// The log probability of each target under this run's own logits, written and checked.
bool write_the_ppl_out(const Cli& c, const tracecmp::Trace& trace, const std::vector<int32_t>& targets, const tracecmp::Trace& teacher, std::string& why) {
    return write_log_probabilities(c.ppl_out, trace, targets.empty() ? teacher.tokens : targets, c.prompt.size(), why);
}

// teacher-forced parity: the logits of each step written to a trace file
int trace_mode(Run& rt) {
    Cli& c = rt.c;
    q4::VulkanModel& model = *rt.model;
    std::string& err = rt.err;
    if (c.trace_out.empty()) { std::printf("model_run: --teacher needs --trace-out\n"); return 2; }
    std::vector<int32_t> targets;   // the stream's own continuation, when --stream-file gives it
    if (!c.stream_file.empty()) {
        if (const int rc = read_stream_file(c, targets); rc != 0) return rc;
    }
    tracecmp::Trace teacher;
    if (!c.teacher_file.empty() && !tracecmp::read_trace(c.teacher_file, teacher, err)) { std::printf("model_run: %s\n", err.c_str()); return 2; }
    if (!c.teacher_file.empty() && teacher.n_vocab != (int64_t) model.vocab()) { std::printf("model_run: the teacher trace has vocabulary %lld, this pack %lld\n", (long long) teacher.n_vocab, (long long) model.vocab()); return 2; }
    const int n = c.steps > 0 ? c.steps : (!targets.empty() ? (int) targets.size() : c.max_new);
    tracecmp::Trace trace;
    const auto t_rec = std::chrono::steady_clock::now();
    const bool chunked = c.opt.prefill_chunk > 1;
    const auto one = trace_step(rt, chunked);
    if (!tracecmp::record(one, c.prompt, n, (int64_t) model.vocab(), !targets.empty() ? &targets : c.teacher_file.empty() ? nullptr : &teacher.tokens, trace, err)) { std::printf("FAILED recording the trace: %s\n", err.c_str()); return 1; }
    if (!tracecmp::write_trace(c.trace_out, trace, err)) { std::printf("model_run: %s\n", err.c_str()); return 1; }
    std::string why; if (!c.ppl_out.empty() && !write_the_ppl_out(c, trace, targets, teacher, why)) { std::printf("FAILED: %s\n", why.c_str()); return 1; }   // the log probability of each target under this run's own logits
    std::printf("the prompt of %zu ids was read %s\n", c.prompt.size(), chunked ? ("in chunks of " + std::to_string(c.opt.prefill_chunk)).c_str() : "one step each");
    std::printf("trace of %d steps written to %s in %.1f s%s; picks:", trace.steps(), c.trace_out.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t_rec).count(),
                !targets.empty() ? " (the stream's own continuation as the teacher)" : c.teacher_file.empty() ? " (free-running)" : " (teacher-forced by the reference's tokens)");
    for (int t : trace.tokens) std::printf(" %d", t);
    std::printf("\n");
    return 0;
}

// the routed experts of one step, a line a layer: the router's scores sorted as the engine picks them, the best first, a tie to the lower index
void write_routes(std::ostream& out, int step, const q4::StepTrace& trace, int used) {
    for (const q4::TracedOp& o : trace.ops) {
        std::vector<int> id(o.values.size());
        for (size_t i = 0; i < id.size(); ++i) id[i] = (int) i;
        std::stable_sort(id.begin(), id.end(), [&](int a, int b) { return o.values[(size_t) a] > o.values[(size_t) b]; });
        out << "ROUTE " << step << ' ' << o.layer;
        for (int i = 0; i < used; ++i) out << ' ' << id[(size_t) i];
        out << '\n';
    }
}

// the state of the plain run: the command line, the model, the tokens taken, the step number, the routes file and the logits
struct FreeRun {
    Cli& c;
    q4::VulkanModel& model;
    std::string& err;
    std::ofstream routes{};
    std::vector<int> out{};
    std::vector<float> lg{};
    int greedy = 0, step_no = 0;
};

// the routes file, or the refusal of the flags that cannot go with it
int open_the_routes_file(const Cli& c, std::ofstream& routes) {
    if (c.routes_file.empty()) return 0;
    if (c.opt.prefill_chunk > 1 || c.dump_step >= 0) { std::printf("--routes reads the prompt token by token: not with --prefill-chunk above 1, nor with --dump-ops\n"); return 2; }
    routes.open(c.routes_file);
    if (!routes) { std::printf("--routes %s: cannot be written\n", c.routes_file.c_str()); return 2; }
    return 0;
}

// one step with the routes written: the router's logits of the step, one line a layer
bool the_routed_step(FreeRun& r, int token) {
    q4::StepTrace trace;
    trace.want_ops = true;
    trace.only_op = "router_logits";
    if (!r.model.step(token, &r.lg, r.greedy, r.err, &trace)) return false;
    write_routes(r.routes, r.step_no++, trace, (int) (MODEL_RUN_PROFILE).n_expert_used);
    return true;
}

// one step, and the ops dump of the step asked for with --dump-ops
bool the_plain_step(FreeRun& r, int token) {
    q4::StepTrace trace;
    const bool dump = r.step_no == r.c.dump_step;
    trace.want_ops = dump;
    if (!r.model.step(token, &r.lg, r.greedy, r.err, dump ? &trace : nullptr)) return false;
    if (dump) {
        const std::string file = r.c.ops_file.empty() ? "ops-step" + std::to_string(r.step_no) + ".bin" : r.c.ops_file;
        std::string why; if (!write_ops(file, r.step_no, trace.ops, why)) { std::printf("FAILED: %s\n", why.c_str()); return false; }
        std::printf("ops of step %d written to %s:\n", r.step_no, file.c_str());
        for (const q4::TracedOp& o : trace.ops) std::printf("  %-18s layer %2d  n %7zu  |x| %.9g\n", o.name.c_str(), o.layer, o.values.size(), l2(o.values));
    }
    ++r.step_no;
    return true;
}

// one step: the routed one when the routes are written, the plain one otherwise
bool the_step(FreeRun& r, int token) {
    return r.routes.is_open() ? the_routed_step(r, token) : the_plain_step(r, token);
}

// the prompt: in chunks (the batched prefill), or one token each
int the_prompt(FreeRun& r) {
    if (r.c.opt.prefill_chunk > 1) {   // the prompt in chunks (the batched prefill); the last prompt row's logits are kept for --prompt-logits
        std::vector<int32_t> ids(r.c.prompt.begin(), r.c.prompt.end());
        if (!r.model.prefill(ids.data(), (int) ids.size(), &r.lg, r.greedy, r.err)) { std::printf("FAILED in the batched prefill: %s\n", r.err.c_str()); return 1; }
        r.step_no = (int) r.c.prompt.size();
        return 0;
    }
    for (size_t i = 0; i < r.c.prompt.size(); ++i)
        if (!the_step(r, r.c.prompt[i])) { std::printf("FAILED at prompt token %zu: %s\n", i, r.err.c_str()); return 1; }
    return 0;
}

// the generated tokens, greedily
int the_generated_tokens(FreeRun& r) {
    for (int n = 0; n < r.c.max_new; ++n) {
        r.out.push_back(r.greedy);
        if (n + 1 < r.c.max_new && !the_step(r, r.greedy)) { std::printf("FAILED at generated token %d: %s\n", n, r.err.c_str()); return 1; }
    }
    return 0;
}

// the tokens of the run and the time it took
void the_summary(FreeRun& r, double s) {
    std::printf("tokens:");
    for (int t : r.out) std::printf(" %d", t);
    std::printf("\n%zu prompt + %d generated tokens in %.1f s (%.2f tokens/s over all steps); pairs on the card %lld, through the host %lld\n", r.c.prompt.size(), r.c.max_new, s,
                (double) (r.c.prompt.size() + (size_t) r.c.max_new) / s, (long long) r.model.handoff_report().card_pairs, (long long) r.model.handoff_report().host_pairs);
}

// a row of logits written to `file`, where one was asked for; false: it could not be, and that was said
bool written_or_said(const std::string& file, const std::vector<float>& logits) {
    std::string why;
    if (file.empty() || write_checked(file, [&](std::ofstream& f) { f.write((const char*) logits.data(), (std::streamsize) (logits.size() * 4)); }, why)) return true;
    std::printf("FAILED: %s\n", why.c_str());
    return false;
}

// the plain run: the prompt, then --max-new generated tokens greedily, the tokens printed
int free_run_mode(Run& rt) {
    FreeRun r{rt.c, *rt.model, rt.err};
    const auto t1 = std::chrono::steady_clock::now();
    if (const int rc = open_the_routes_file(rt.c, r.routes); rc != 0) return rc;
    if (const int rc = the_prompt(r); rc != 0) return rc;
    if (!written_or_said(rt.c.prompt_logits_file, r.lg)) return 1;
    if (const int rc = the_generated_tokens(r); rc != 0) return rc;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    the_summary(r, s);
    if (!written_or_said(rt.c.logits_file, r.lg)) return 1;
    std::printf("HOST_EVENT_QUEUE whole_run peak_submits=%llu peak_commands=%llu max_events_open=%d\n", (unsigned long long) rt.e.dev->host_queue_peak().submits,
                (unsigned long long) rt.e.dev->host_queue_peak().commands, rt.e.dev->host_queue_peak().events);   // the most made while a host event was open (one open stretch)
    return 0;
}

// the model, then the one mode the options ask for
int run_modes(Run& rt) {
    Cli& c = rt.c;
    if (const int rc = open_model_phase(rt); rc != 0) return rc;
    if (!c.window_sizes.empty()) return window_cost_mode(rt);
    if (c.speed_runs > 0) {
        const int rc = speed_mode(rt);
        rt.speed_exit = rc;
        if (!c.profile || rc == 1) return rc;   // a failed protocol ends the run; with --profile the profile follows a finished one
    }
    if (c.host_steps > 0) return host_steps_mode(rt);
    if (c.profile) return profile_mode(rt);
    if (c.score_chunks) return score_chunks_mode(rt);
    if (!c.trace_out.empty() || !c.teacher_file.empty()) return trace_mode(rt);
    return free_run_mode(rt);
}

}  // namespace

// what the device ran, at every exit of the run: `ran: <shader> <dispatches>` lines and a total (VulkanDevice::kernels_ran), to be read against the `kernels:` line of the plan
struct RanAtExit {
    Env& env;
    ~RanAtExit() { std::printf("%s", env.dev->kernels_ran().c_str()); }
};

int main(int argc, char** argv) {
    if (const int rc = utility_command(argc, argv); rc >= 0) return rc;
    if (const int rc = comparison_command(argc, argv); rc >= 0) return rc;
    if (argc < 2) { std::fprintf(stderr, "usage: model_run PACK [--plan] [--device N] [--card-slots K] [--layer-budget-mib M] [--ring-slots S] [--max-cells C] [--ple-io direct|ram|auto] [--tokens-file F | --tokens LIST] [--max-new N] [--logits FILE]\n"); return 2; }
    Cli cli;
    cli.path = argv[1];
    if (const int rc = parse_command_line(argc, argv, cli); rc != 0) return rc;
    if (cli.print_args) {
        std::printf("model_run args: prompt_len=%d speed_runs=%d stream_file=%s steps=%d trace_out=%s ppl_out=%s tokens=%zu pipeline_stats=%d routes=%s expert_kernel=%s\n", cli.prompt_len, cli.speed_runs, cli.stream_file.c_str(), cli.steps, cli.trace_out.c_str(), cli.ppl_out.c_str(),
                    cli.prompt.size(), cli.pipeline_stats ? 1 : 0, cli.routes_file.c_str(), kExpertKernelNames[(int) cli.opt.expert_kernel]);
        return 0;
    }
    Run r(cli);
    bool done = false;
    if (const int rc = plan_phase(r, done); rc != 0 || done) return rc;
    if (cli.prompt.empty() && cli.stream_file.empty()) { std::fprintf(stderr, "model_run: a prompt is needed (--tokens or --tokens-file)\n"); return 2; }
    if (const int rc = open_device(r); rc != 0) return rc;
    RanAtExit ran_at_exit{r.e};
    if (cli.sync_timeout_s > 0) r.e.dev->set_sync_timeout_ns((uint64_t) cli.sync_timeout_s * 1000000000ull);
    q4::VulkanModel model;
    r.model = &model;
    return run_modes(r);
}
