// include/basalt/backend/list.hpp - the text of --list-backends.
//
// One line per backend, then the host line and the line saying what auto would do:
//   <name>: available|unavailable|not compiled in[, <reason>]; devices: <n> (<name> ...); caps: ...; ops: n/N[, missing: ...]
//   host: physical cores N, ISA avx2|neon|none, pinned RAM arena: yes|no
//   auto would pick: <name> (<device>)      or      auto would refuse: <reasons>
// The exit code is 0 when at least one backend is available, 1 otherwise.
#pragma once

#include "basalt/backend/builder.hpp"
#include "basalt/backend/policy.hpp"

#include <string>
#include <vector>

namespace basalt::backend {

/// The facts of the host the expert path runs on (the CPU pool is a tier of the engine, not a backend).
struct HostFacts {
    int physical_cores = 0;
    std::string isa;                  ///< "avx512", "avx2", "neon", "none"
    bool pinned_arena = false;
};
HostFacts detect_host_facts();

/// `reports` in registration order, one per compiled backend; names of the policy table without a report print as not
/// compiled in. `choice` is what auto would do on those reports.
std::string list_backends_text(const std::vector<ProbeReport>& reports, const BackendChoice& choice, const PolicyTable& table,
                               const HostFacts& host);
/// The refusal of a model on a backend no model runs on yet: what was refused, how much of the op table is filled, and what
/// a real pack still needs (`needs` empty: that clause is left out).
std::string no_model_text(const std::string& backend, const OpsSummary& ops, const std::string& needs);
/// One line per backend for a named model: "<name>: runs <model>" or "<name>: cannot run <model>: <what is missing>", over the devices
/// the reports list (the one each backend was probed on, device 0 where none was, unless `device` names one). What `--list-backends` prints under its lines when a model is named.
std::vector<std::string> workload_lines(const std::vector<ProbeReport>& reports, const Workload& w, int device = -1);
/// What `--list-backends` was given after its name: a model to say what each backend can run, a device word, and whether a fallback may
/// use an unpaired device.
struct ListRequest {
    std::string model;                 ///< a workload's name (workload_named); empty names none
    std::string device;                ///< a number, a UUID prefix or a PCI address (selector.hpp); empty is device 0
    bool allow_unpaired = false;
};
/// Reads `--model NAME`, `--device WORD` and `--backend-allow-unpaired` from the words after `--list-backends`; the reason of a refusal in `error`.
bool parse_list_args(const std::vector<std::string>& args, ListRequest& out, std::string& error);
/// The whole of `--list-backends`: every backend probed over `entries`, the listing, and, when a model is named, what each backend can run
/// of it (and the backend `auto` would pick for it). `exit_code` is 0 when a backend is available, 1 when none is, 2 for a refused request:
/// the text is then the reason alone, for the caller's log.
std::string list_backends_report(const ListRequest& request, const std::vector<BackendEntry>& entries, const ProbeFn& probe, const PolicyTable& table,
                                 const HostFacts& host, int& exit_code);
/// 0 when at least one report is Available with a device, else 1.
int list_backends_exit_code(const std::vector<ProbeReport>& reports);

}  // namespace basalt::backend
