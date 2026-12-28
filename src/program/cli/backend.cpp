#include "backend.hpp"

#include "basalt/backend/builder.hpp"
#include "basalt/backend/list.hpp"
#include "basalt/backend/plan_json.hpp"
#include "backend_flags.hpp"
#include "basalt/backend/policy.hpp"
#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"
#include "basalt/log.hpp"
#include "basalt/model/op_registry.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace basalt::program::cli {

namespace be = basalt::backend;

namespace {

const char* const kLogTag = "basalt";   // the area every start line of this directory is written under

// "name (device, bus)", the one place the chosen device is spelled
std::string device_text(const be::BackendChoice& c) {
    std::string s = c.device.name;
    if (!c.device.bus_id.empty()) s += ", " + c.device.bus_id;
    return s;
}

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t nl = text.find('\n', at);
        out.push_back(text.substr(at, nl == std::string::npos ? std::string::npos : nl - at));
        if (nl == std::string::npos) break;
        at = nl + 1;
    }
    return out;
}

// a refused start or request: every line of the reason in the log, and the exit code
int refused(const std::string& reason) {
    for (const std::string& line : lines_of(reason)) basalt::log::error(kLogTag, "%s", line.c_str());
    return 2;
}

}  // namespace

int list_backends_command(const std::vector<std::string>& args) {
    be::register_builtin_backends();
    be::ListRequest request;
    std::string error;
    if (!be::parse_list_args(args, request, error)) {
        basalt::log::error(kLogTag, "%s", error.c_str());
        return 2;
    }
    int code = 0;
    const std::string text = be::list_backends_report(request, be::backends(), be::probe_registered, be::default_policy(), be::detect_host_facts(), code);
    if (code == 2) return refused(text);
    std::fputs(text.c_str(), stdout);
    return code;
}

std::optional<int> select_backend(CommonOptions& o, const std::string& arch) {
    be::register_builtin_backends();
    const be::BackendChoice choice =
        be::BackendBuilder()
            .want(o.backend.empty() ? be::kBackendAuto : o.backend)
            .device(0)
            .device_selector(o.device)
            .allow_unpaired(o.backend_allow_unpaired)
            .choose(be::backends(), be::probe_registered);
    if (choice.name.empty()) return refused(choice.error);   // its first line says what was refused, every reason has a line under it
    // the choice, then each other backend's state, on one line
    std::string line = "backend: " + choice.name + " (" + device_text(choice) + ")";
    for (const std::string& l : choice.log)
        if (l.rfind(choice.name + ": chosen", 0) != 0) line += "; " + l;
    basalt::log::info(kLogTag, "%s", line.c_str());
    o.backend_chosen = choice.name;
    if (choice.name == be::kBackendCuda) return std::nullopt;
    // A backend other than CUDA runs the models that have a start on it (model/op_start.hpp). When auto got here, CUDA was not usable: the start says
    // that and the reason, so a slower start is never a surprise.
    if (!arch.empty() && basalt::model::find_op_model(arch, choice.name) != nullptr) {
        std::string auto_reason;
        if (o.backend.empty() || o.backend == be::kBackendAuto) {
            std::string why = "not usable";
            for (const std::string& l : choice.log)
                if (l.rfind(std::string(be::kBackendCuda) + ":", 0) == 0) why = l.substr(std::strlen(be::kBackendCuda) + 1);
            basalt::log::warn(kLogTag, "backend: auto fell back to %s because CUDA is %s", choice.name.c_str(), why.c_str());
            auto_reason = why;
        }
        // what the flags the user gave mean on this backend: refused by name (exit 2) where it would change the result, else a notice, never a silent difference
        const StartFlagVerdict verdict = check_start_flags(o.given_flags, o.kv, o.gpu, choice.name, auto_reason);
        for (const std::string& n : verdict.notices) basalt::log::warn(kLogTag, "%s", n.c_str());
        for (const std::string& r : verdict.refusals) basalt::log::error(kLogTag, "%s", r.c_str());
        if (!verdict.refusals.empty()) return 2;
        return std::nullopt;
    }
    // no model of this architecture runs on the chosen backend: say so with what it does implement and what a real pack still needs
    be::OpsSummary ops;
    for (const be::ProbeReport& r : choice.reports)
        if (r.name == choice.name) ops = r.ops;
    std::string needs;
    if (const be::BackendEntry* entry = be::find_backend(choice.name)) {
        if (std::unique_ptr<be::Backend> b = entry->make()) needs = b->real_pack_needs();
    }
    basalt::log::error(kLogTag, "%s", (arch.empty() ? be::no_model_text(choice.name, ops, needs)
                                                    : arch + " has no start on the " + choice.name + " backend yet; " + be::no_model_text(choice.name, ops, needs)).c_str());
    return 2;
}

std::optional<int> plan_on_backend(CommonOptions& o, const std::string& arch, const std::string& kv_json) {
    if (!o.gpu_plan || arch.empty()) return std::nullopt;
    be::register_builtin_backends();
    const be::BackendChoice choice = be::BackendBuilder()
                                         .want(o.backend.empty() ? be::kBackendAuto : o.backend)
                                         .device(0)
                                         .device_selector(o.device)
                                         .allow_unpaired(o.backend_allow_unpaired)
                                         .choose(be::backends(), be::probe_registered);
    if (choice.name.empty()) {
        // a backend that cannot run has no plan: the refusal is the answer, as it is for the start. Where CUDA is built in and was not passed over by name, its own dry run answers, card or not
        const bool cuda_answers = be::find_backend(be::kBackendCuda) != nullptr && (o.backend.empty() || o.backend == be::kBackendAuto || o.backend == be::kBackendCuda);
        return cuda_answers ? std::nullopt : std::optional<int>(refused(choice.error));
    }
    if (choice.name == be::kBackendCuda || basalt::model::find_op_model(arch, choice.name) == nullptr) return std::nullopt;
    be::PlanFacts f;
    f.arch = o.arch;
    f.model = o.model_name;
    f.community_kv = o.community_kv;
    f.quality_flags = o.quality_flags;
    f.quality_window = o.quality_window;
    f.spec = !o.spec_given ? be::kSpecAtStart : o.spec >= 2 ? o.spec : 0;   // the verify window asked for (0: one token a window); without --spec the start chooses
    f.max_context = o.max_context;
    for (const auto& l : o.lossy) f.lossy += (f.lossy.empty() ? "" : ",") + l.flag;
    f.kv_json = kv_json;
    f.memory_json = "null,\"memory_reason\":\"the memory of a start on the " + choice.name + " backend is reported by the start itself\"";
    std::printf("%s\n", be::plan_json(choice, f).c_str());
    return 0;
}

}  // namespace basalt::program::cli
