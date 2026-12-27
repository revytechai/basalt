// tests/program/backend_start_reserves_test.cpp - the way --vram-reserve-mib gets from the command line's options into a model's start request: start_on_backend (program/generate/
// backend_start.cpp) opens the device of the chosen backend and hands the request to the model's factory. A factory registered for a made-up model keeps the request it is given and
// refuses to make a model; the test reads what it kept. (--ram-reserve-mib goes by the program's own setting, which the real factory reads: auto_size_reserves_test.)
#include "basalt/model/adapter.hpp"
#include "basalt/model/op_registry.hpp"
#include "basalt/program/options.hpp"
#include "stub_adapter.hpp"
#include "program/generate/backend_start.hpp"

#include "vulkan_test.hpp"

using namespace vkt;
namespace md = basalt::model;

namespace {

md::OpModelRequest g_seen;
int g_calls = 0;
int g_chosen = 0;        // the rows of a verify window the stand-in chooses (0: none)
int g_spec = -1;          // the --spec the program holds after the start
int g_lookup = -1;        // the prompt lookup the program holds after the start

std::unique_ptr<basalt::backend::OpModel> capture(basalt::backend::Device&, md::OpModelRequest& request, std::string& err) {
    if (g_chosen > 0) request.window_rows = g_chosen;   // the rows the start chose, as the model's factory writes them
    g_seen = request;
    ++g_calls;
    err = "kept the request";
    return nullptr;
}

md::Result start_with(int vram_mib, bool given, int batch = 0, bool serve = false) {
    basalt::program::CommonOptions o;
    o.batch = batch;
    o.serve = serve;
    o.model = "unused";
    o.arch = "reserve-capture";
    o.backend_chosen = "vulkan";
    o.device = "0";   // a CPU implementation (lavapipe) runs only when the device is named: this test is about the request, not the choice of device
    o.vram_reserve_mib = vram_mib;
    o.vram_reserve_given = given;
    if (given) o.given_flags.push_back("--vram-reserve-mib"), o.drafter_given = "dflash2", o.reproducible = true;
    const stub::StubAdapter adapter("reserve-capture", "capture");
    md::ModelDesc desc;
    desc.arch = "reserve-capture";
    md::Started started;
    return basalt::program::generate::start_on_backend(o, adapter, desc, started);
}

// a start with the rows of a verify window: the user's (--spec, given or not) and the rows the stand-in chooses (0: none)
md::Result start_with_spec(int spec, bool spec_given, int chosen) {
    g_chosen = chosen;
    basalt::program::CommonOptions o;
    o.serve = true;
    o.spec = spec;
    o.spec_given = spec_given;
    o.model = "unused";
    o.arch = "reserve-capture";
    o.backend_chosen = "vulkan";
    o.device = "0";
    const stub::StubAdapter adapter("reserve-capture", "capture");
    md::ModelDesc desc;
    desc.arch = "reserve-capture";
    md::Started started;
    const md::Result r = basalt::program::generate::start_on_backend(o, adapter, desc, started);
    g_spec = o.spec;
    g_lookup = o.suffix_draft;
    return r;
}

}  // namespace

int main() {
    {
        Env probe;
        open_or_skip(probe);   // 77 where there is no device
    }
    md::register_op_model("reserve-capture", "vulkan", capture);
    const md::Result given = start_with(321, true);
    CHECK_MSG(g_calls == 1 && !given.ok(), "the factory was asked once and refused: %d calls, %s", g_calls, given.message.c_str());
    CHECK_MSG(g_seen.vram_reserve_given && g_seen.vram_reserve_mib == 321, "--vram-reserve-mib 321 reached the request as %d (given %d)", g_seen.vram_reserve_mib, (int) g_seen.vram_reserve_given);
    CHECK_MSG(g_seen.drafter == "dflash2" && g_seen.reproducible, "--drafter dflash2 --reproducible reached the request as '%s', %d", g_seen.drafter.c_str(), (int) g_seen.reproducible);
    const md::Result unset = start_with(0, false);
    CHECK(g_seen.drafter.empty() && !g_seen.reproducible);
    CHECK_MSG(g_calls == 2 && !unset.ok(), "the second start: %d calls", g_calls);
    CHECK_MSG(!g_seen.vram_reserve_given, "a flag not given reached the request as given");
    const md::Result zero = start_with(0, true);   // 0 given is 0, not "not given"
    CHECK_MSG(g_calls == 3 && !zero.ok() && g_seen.vram_reserve_given && g_seen.vram_reserve_mib == 0, "--vram-reserve-mib 0 reached the request as %d (given %d)", g_seen.vram_reserve_mib,
              (int) g_seen.vram_reserve_given);
    // a session for each request a server runs at once (--max-running, the options' batch); one where it is not given, and for a run that is no server
    for (const auto& [batch, serve, sessions] : {std::tuple{3, true, 3}, std::tuple{0, true, 1}, std::tuple{3, false, 1}}) {
        (void) start_with(0, false, batch, serve);
        CHECK_MSG(g_seen.sessions == sessions, "%d at once%s reached the request as %d", batch, serve ? "" : ", no server", g_seen.sessions);
    }
    // the rows of a verify window: the user's (--spec) or the start's own. No --spec: the request says it was not given, and the rows the start chose are what the program holds, with the prompt lookup on.
    (void) start_with_spec(0, false, 4);
    CHECK_MSG(!g_seen.window_rows_given, "a --spec that was not given reached the request as given");
    CHECK_MSG(g_spec == 4, "the rows the start chose are 4, the program holds %d", g_spec);
    CHECK_MSG(g_lookup > 0, "the prompt lookup is off with the rows the start chose (%d)", g_lookup);
    // --spec 0: the user's rows, no drafts, and no prompt lookup
    (void) start_with_spec(0, true, 0);
    CHECK_MSG(g_seen.window_rows_given, "a --spec 0 did not reach the request as given");
    CHECK_MSG(g_spec == 0, "a --spec 0 reached the program as %d", g_spec);
    CHECK_MSG(g_lookup == 0, "the prompt lookup is on with --spec 0 (%d)", g_lookup);
    // --spec 8: the user's rows, as given
    (void) start_with_spec(8, true, 0);
    CHECK_MSG(g_seen.window_rows_given && g_seen.window_rows == 8, "--spec 8 reached the request as %d (given %d)", g_seen.window_rows, (int) g_seen.window_rows_given);
    CHECK_MSG(g_spec == 8, "--spec 8 reached the program as %d", g_spec);
    return finish("backend_start_reserves_test");
}
