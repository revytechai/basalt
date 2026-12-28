// tests/offload/model_run_small_test.cpp - model_run (tests/offload/model_run.cpp, built into this program for the tests' small model of four layers) from its command line to its exit code, in the
// modes an on-device run uses: a prompt in chunks then generated tokens, all kernel forms asked for, a profile of decode steps, a profile of windows. Each once with --pipeline-stats: on a device
// with VK_KHR_pipeline_executable_properties a line for each kernel, on one without it (lavapipe) the one line that says so; without the switch none.
#include "model_pack.hpp"
#include "watched_model.hpp"

#define MODEL_RUN_PROFILE modelpack::kProfile
#define main model_run_main
#include "model_run.cpp"
#undef main

#include "basalt/platform/system.hpp"

#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>

namespace {

constexpr char kAsModelRun[] = "--as-model-run";   // this program, started by itself: model_run with the arguments after it, then its exit code on a line of its own
constexpr char kExitLine[] = "model_run_small_test: exit ";
std::string g_self;

/// What model_run wrote (its output and its log) and its exit code.
struct Ran { int rc = -1; std::string log; };

/// What model_run wrote (its output and its log) and its exit code. `quiet`: the log is kept but not printed, for the runs that are meant to fail (their text would read as a failure of this test).
Ran run_with(const std::string& pack, std::vector<std::string> args, bool quiet = false) {
    args.insert(args.begin(), {g_self, kAsModelRun, pack, "--tokens", "1,2,3,4,5,6,7,8", "--max-cells", "32", "--card-slots", "8", "--prefill-chunk", "16", "--sync-timeout-s", "120"});
    Ran r;
    const std::optional<std::string> out = basalt::platform::capture_output(args, true);
    if (!out) { std::printf("FAIL: %s did not start or gave no output\n", g_self.c_str()); ++vkt::g_fail; return r; }
    r.log = *out;
    if (const size_t at = r.log.rfind(kExitLine); at != std::string::npos) r.rc = std::atoi(r.log.c_str() + at + sizeof kExitLine - 1);
    if (!quiet) std::fputs(r.log.c_str(), stdout);
    return r;
}

int count(const std::string& text, const std::string& what) {
    int n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

// --routes: a line for every step and layer, with the model's experts of a row, each once; and refused beside a prompt read in chunks, which keeps no router scores
void routes(const std::string& pack, const std::filesystem::path& file) {
    std::printf("== --routes\n");
    CHECK(run_with(pack, {"--max-new", "4", "--routes", file.string()}).rc == 2 && !std::filesystem::exists(file));   // run_with asks for chunks of 16
    const Ran r = run_with(pack, {"--max-new", "4", "--prefill-chunk", "1", "--routes", file.string()});
    CHECK_MSG(r.rc == 0, "exit %d", r.rc);
    std::ifstream in(file);
    int lines = 0;
    const int layers = (int) modelpack::kProfile.n_layers, experts = (int) modelpack::kProfile.n_expert, used = (int) modelpack::kProfile.n_expert_used;
    for (std::string line; std::getline(in, line); ++lines) {
        std::istringstream words(line);
        std::string name;
        int step = -1, layer = -1;
        words >> name >> step >> layer;
        CHECK_MSG(name == "ROUTE" && step == lines / layers && layer == lines % layers, "line %d: %s", lines, line.c_str());
        std::set<int> row;
        for (int e; words >> e;) CHECK_MSG(e >= 0 && e < experts && row.insert(e).second, "line %d: %s", lines, line.c_str());
        CHECK_MSG((int) row.size() == used, "line %d: %s", lines, line.c_str());
    }
    CHECK_MSG(lines == (8 + 3) * layers, "%d lines for 8 prompt tokens, 3 steps after them and %d layers", lines, layers);
}

// --score-chunks: every position read in a chunk gives the row that single tokens give, and the mode refuses to run without a chunk
void score_chunks(const std::string& pack, const std::filesystem::path& dir) {
    std::printf("== --score-chunks\n");
    const std::string ids = (dir / "stream.ids").string(), one = (dir / "one.tsv").string(), chunked = (dir / "chunked.tsv").string();
    std::ofstream(ids) << "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24";
    CHECK(run_with(pack, {"--stream-file", ids, "--prompt-len", "4", "--trace-out", (dir / "one.trace").string(), "--ppl-out", one, "--prefill-chunk", "1"}).rc == 0);
    const Ran r = run_with(pack, {"--stream-file", ids, "--prompt-len", "4", "--score-chunks", "--ppl-out", chunked, "--prefill-chunk", "8"});
    CHECK_MSG(r.rc == 0 && count(r.log, "SCORED 20 positions read in 3 chunks of 8") == 1, "exit %d", r.rc);
    std::ifstream a(one), b(chunked);
    int rows = 0;
    for (std::string x, y; std::getline(a, x); ++rows) CHECK_MSG(std::getline(b, y) && x == y, "row %d: one token at a time gives %s, a chunk gives %s", rows, x.c_str(), y.c_str());
    CHECK_MSG(rows == 20, "%d rows of 20 positions", rows);
    CHECK(run_with(pack, {"--stream-file", ids, "--prompt-len", "4", "--score-chunks", "--ppl-out", chunked, "--prefill-chunk", "1"}).rc == 2);
}

// The ops dump read back: the counts in the file are bounded by the file itself, so a file that claims more than it holds is refused and nothing big is allocated. The limit below is
// what turns an allocation that would not fit into an error instead of the machine's memory.
void ops_dump_bounds(const std::filesystem::path& dir) {
    std::printf("== the ops dump's own counts\n");
    const std::string many = (dir / "ops-many.bin").string(), wide = (dir / "ops-wide.bin").string();
    const char magic[8] = {'B', 'O', 'P', 'S', '1', 0, 0, 0};
    {   // the header, a step and a count of 0xffffffff: no record follows
        std::ofstream f(many, std::ios::binary);
        const int32_t step = 0;
        const uint32_t count = 0xffffffffu;
        f.write(magic, 8);
        f.write((const char*) &step, 4);
        f.write((const char*) &count, 4);
    }
    {   // one op whose values claim 1 << 28 floats: the file holds none of them
        std::ofstream f(wide, std::ios::binary);
        const int32_t step = 0;
        const uint32_t count = 1;
        const uint32_t len = 1, n = 1u << 28;
        const int32_t layer = 0;
        f.write(magic, 8);
        f.write((const char*) &step, 4);
        f.write((const char*) &count, 4);
        f.write((const char*) &len, 4);
        f.write("x", 1);
        f.write((const char*) &layer, 4);
        f.write((const char*) &n, 4);
    }
    struct rlimit lim;
    CHECK(getrlimit(RLIMIT_AS, &lim) == 0);
    const struct rlimit was = lim;
    lim.rlim_cur = 2ull * 1024 * 1024 * 1024;
    CHECK(setrlimit(RLIMIT_AS, &lim) == 0);
    int step = 0;
    std::vector<q4::TracedOp> ops;
    CHECK_MSG(!read_ops(many, step, ops), "a dump claiming 0xffffffff ops was read");
    CHECK_MSG(!read_ops(wide, step, ops), "a dump claiming an op of 1 << 28 values was read");
    CHECK(setrlimit(RLIMIT_AS, &was) == 0);
}

// Two dumps compared: the one with an extra op is not the same work, and the comparison says so
void compare_ops_counts(const std::filesystem::path& dir) {
    std::printf("== two dumps compared\n");
    const std::string a = (dir / "ops-a.bin").string(), b = (dir / "ops-b.bin").string();
    const q4::TracedOp one{"matvec", 0, {1.0f, 2.0f}}, two{"add", 1, {3.0f}};
    std::string why;
    CHECK(write_ops(a, 0, {one}, why));
    CHECK(write_ops(b, 0, {one, two}, why));
    CHECK_MSG(compare_ops(a, a) == 0, "a dump against itself is not the same");
    CHECK_MSG(compare_ops(a, b) == 1, "a dump with an extra op was called the same");
    CHECK_MSG(compare_ops(b, a) == 1, "a dump with an op missing was called the same");
}

// The files the run writes: a path that cannot be written is a failure, not a file
void unwritable_outputs(const std::string& pack, const std::filesystem::path& dir) {
    std::printf("== the files the run writes\n");
    const std::string bad = (dir / "no-such-folder" / "out.bin").string();
    const std::string ids = (dir / "stream.ids").string();
    std::ofstream(ids) << "1,2,3,4,5,6,7,8";
    {
        const Ran r = run_with(pack, {"--max-new", "1", "--logits", bad}, true);
        CHECK_MSG(r.rc != 0, "--logits to a path that cannot be written: exit %d", r.rc);
    }
    {
        const Ran r = run_with(pack, {"--max-new", "1", "--prompt-logits", bad}, true);
        CHECK_MSG(r.rc != 0, "--prompt-logits to a path that cannot be written: exit %d", r.rc);
    }
    {
        const Ran r = run_with(pack, {"--max-new", "1", "--prefill-chunk", "1", "--dump-ops", "0", "--ops-file", bad}, true);
        CHECK_MSG(r.rc != 0, "--ops-file to a path that cannot be written: exit %d", r.rc);
        CHECK_MSG(count(r.log, "written to") == 0, "the ops were reported as written");
    }
    {
        const Ran r = run_with(pack, {"--stream-file", ids, "--prompt-len", "4", "--score-chunks", "--ppl-out", bad, "--prefill-chunk", "4"}, true);
        CHECK_MSG(r.rc != 0, "--ppl-out to a path that cannot be written: exit %d", r.rc);
    }
}

// The options whose value is not there, and the ones whose value is not one of the named: a usage error that names the option
void usage_errors(const std::string& pack) {
    std::printf("== the command line's values\n");
    for (const char* opt : {"--card-slots", "--layer-budget-mib", "--max-cells", "--tokens", "--ple-io"}) {
        const Ran r = run_with(pack, {opt}, true);
        CHECK_MSG(r.rc == 2, "%s with no value: exit %d", opt, r.rc);
        CHECK_MSG(r.log.find(opt) != std::string::npos, "%s with no value: the option is not named", opt);
    }
    {
        const Ran r = run_with(pack, {"--card-slots", ""}, true);
        CHECK_MSG(r.rc == 2 && r.log.find("--card-slots needs a value") != std::string::npos, "--card-slots with an empty value: exit %d", r.rc);
    }
    {
        const Ran r = run_with(pack, {"--ple-io", "typo"}, true);
        CHECK_MSG(r.rc == 2 && r.log.find("--ple-io is direct, ram or auto") != std::string::npos, "--ple-io with a value that is not one of the named: exit %d", r.rc);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc > 1 && std::string(argv[1]) == kAsModelRun) {
        argv[1] = argv[0];
        const int rc = model_run_main(argc - 1, argv + 1);
        std::fflush(stdout);
        std::printf("\n%s%d\n", kExitLine, rc);
        return 0;   // the code is in the line: the caller reads the output of a program that ended well
    }
    g_self = argv[0];
    {
        vkt::Env e;
        vkt::open_or_skip(e);
    }
    synth::TempDir dir;
    const std::string pack = tiny::write_small_model(dir.path);
    const std::vector<std::vector<std::string>> modes = {
        {"--max-new", "4"},
        {"--max-new", "4", "--expert-rows", "8", "--shuffle-tree", "--dense-rows4", "--dense-tokens16", "--dense-min-rows", "2", "--dense-matrix", "--attend-lanes", "--overlap", "--argmax-split", "--route-rank", "--act-lanes", "--fusion"},
        {"--profile", "--profile-steps", "2"},
        {"--window-cost", "1,2", "--windows", "1", "--window-profile"},
    };
    for (std::vector<std::string> args : modes) {
        std::printf("== %s\n", args[0].c_str());
        const Ran off = run_with(pack, args);
        CHECK_MSG(off.rc == 0, "exit %d", off.rc);
        CHECK(count(off.log, "pipeline statistics: ") == 0);
        args.push_back("--pipeline-stats");
        const Ran on = run_with(pack, args);
        CHECK_MSG(on.rc == 0, "with --pipeline-stats: exit %d", on.rc);
        const int kernels = count(on.log, "pipeline statistics: kernel="), refused = count(on.log, "pipeline statistics: not available: ");
        CHECK_MSG(refused == 1 ? kernels == 0 : refused == 0 && kernels > 10, "%d kernels, %d refusals", kernels, refused);
    }
    routes(pack, dir.path / "routes.txt");
    score_chunks(pack, dir.path);
    ops_dump_bounds(dir.path);
    compare_ops_counts(dir.path);
    unwritable_outputs(pack, dir.path);
    usage_errors(pack);
    return vkt::finish("model_run_small_test");
}
