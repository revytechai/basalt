// src/backend/list.cpp - the text of --list-backends.
#include "basalt/backend/list.hpp"

#include "size_text.hpp"

#include "basalt/backend/pairing.hpp"

#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>

namespace basalt::backend {

namespace {

constexpr uint64_t kKiB = 1ull << 10;

std::string caps_text(const Capabilities& c) {
    std::vector<std::string> parts;
    if (c.unified_memory) parts.push_back("unified memory");
    if (c.f16_arith) parts.push_back("f16");
    if (c.f16_storage) parts.push_back("f16 storage");
    if (c.int8_dot) parts.push_back("int8 dot");
    if (!c.int8_dot_note.empty()) parts.push_back("int-dot unavailable (" + c.int8_dot_note + ")");
    if (c.subgroup_size != 0) parts.push_back("subgroup " + std::to_string(c.subgroup_size));
    if (c.shared_bytes != 0) parts.push_back("shared " + std::to_string(c.shared_bytes / kKiB) + " KiB");
    if (c.max_storage_buffers != 0) parts.push_back("storage buffers " + std::to_string(c.max_storage_buffers));
    if (c.total_bytes != 0) {
        std::string mem = "memory " + size_text(c.total_bytes);
        // where free memory comes from is said with it: the driver's budget, or the total less this backend's own allocations
        if (c.free_source == FreeBytesSource::Budget) mem += ", free " + size_text(c.free_bytes) + " (budget)";
        else if (c.free_source == FreeBytesSource::OwnAllocations) mem += ", free " + size_text(c.free_bytes) + " (total minus own allocations)";
        if (c.host_visible_device_bytes != 0) mem += ", host-visible device memory: " + size_text(c.host_visible_device_bytes);
        parts.push_back(mem);
    }
    std::string s;
    for (const std::string& p : parts) s += (s.empty() ? "" : ", ") + p;
    return s;
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += (s.empty() ? "" : ", ") + x;
    return s;
}

std::string report_line(const ProbeReport& r) {
    bool usable = r.state == ProbeState::Available && !r.devices.empty();
    std::string line = r.name + ": " + (usable ? "available" : "unavailable");
    if (!usable) line += ", " + (r.state == ProbeState::Available ? std::string("probe reported available with no device") : r.reason);
    line += "; devices: " + std::to_string(r.devices.size());
    if (!r.devices.empty()) {
        std::string names;
        for (const DeviceDesc& d : r.devices) names += (names.empty() ? "" : ", ") + std::to_string(d.index) + ": " + d.name;
        line += " (" + names + ")";
        // the capabilities of the device that was probed; of the first one where none was
        const size_t at = r.probed_device >= 0 && r.probed_device < (int) r.devices.size() ? (size_t) r.probed_device : 0;
        const std::string caps = caps_text(r.devices[at].caps);
        if (!caps.empty()) line += "; caps: " + caps;
    }
    if (r.ops.total != 0) {
        line += "; ops: " + std::to_string(r.ops.implemented) + "/" + std::to_string(r.ops.total);
        if (!r.ops.note.empty()) line += " (" + r.ops.note + ")";
        else if (!r.ops.missing.empty()) line += ", missing: " + join(r.ops.missing);
    }
    return line;
}

// "cuda 0: NVIDIA GB10 [integrated], uuid 11111111.., pci 0000:01:00.0": a device with what names it, the UUID shortened
std::string device_line(const std::string& backend, const DeviceDesc& d) {
    constexpr size_t kUuidShown = 8;
    std::string s = "  " + backend + " " + std::to_string(d.index) + ": " + d.name + " [" + device_kind_name(d.kind) + "], ";
    s += d.uuid.empty() ? std::string("no uuid") : "uuid " + d.uuid.substr(0, kUuidShown) + "..";
    s += d.bus_id.empty() ? std::string(", no pci address") : ", pci " + d.bus_id;
    return s;
}

// every device of every backend, then which device of the first backend that lists any is which device of each other
std::string devices_text(const std::vector<ProbeReport>& reports) {
    std::vector<const ProbeReport*> listing;
    for (const ProbeReport& r : reports)
        if (!r.devices.empty()) listing.push_back(&r);
    if (listing.empty()) return {};
    std::string out = "devices:\n";
    for (const ProbeReport* r : listing)
        for (const DeviceDesc& d : r->devices) out += device_line(r->name, d) + "\n";
    const ProbeReport& ref = *listing[0];
    for (size_t k = 1; k < listing.size(); ++k) {
        const ProbeReport& other = *listing[k];
        const Pairing p = pair_devices(ref.devices, other.devices);
        out += "pairing (" + ref.name + " -> " + other.name + "):\n";
        std::vector<bool> matched(other.devices.size(), false);
        for (size_t i = 0; i < ref.devices.size(); ++i) {
            const std::string left = "  " + ref.name + " " + std::to_string(ref.devices[i].index) + ": " + ref.devices[i].name;
            if (p.b_of_a[i] < 0) {
                const bool no_identity = ref.devices[i].uuid.empty() && ref.devices[i].bus_id.empty() && ref.devices[i].luid.empty();
                out += left + ": unpaired in " + other.name + (no_identity ? " (no uuid, pci address or luid to match)" : "") + "\n";
                continue;
            }
            matched[(size_t) p.b_of_a[i]] = true;
            const DeviceDesc& o = other.devices[(size_t) p.b_of_a[i]];
            out += left + " = " + other.name + " " + std::to_string(o.index) + ": " + o.name + " (" + pair_key_name(p.by[i]) + ")\n";
        }
        for (size_t j = 0; j < other.devices.size(); ++j)
            if (!matched[j]) out += "  " + other.name + " " + std::to_string(other.devices[j].index) + ": " + other.devices[j].name + ": no device of " + ref.name + "\n";
    }
    return out;
}

}  // namespace

HostFacts detect_host_facts() {
    HostFacts h;
    h.physical_cores = platform::cpu_info().physical_cores;
#if defined(BASALT_ARCH_ARM64)
    h.isa = "neon";
#else
    h.isa = platform::cpu_has_avx512_bf16() ? "avx512" : platform::cpu_has_avx2() ? "avx2" : "none";
#endif
    h.pinned_arena = false;   // pinning is the engine's, read by the start that owns a device; this layer holds no device
    return h;
}

std::string list_backends_text(const std::vector<ProbeReport>& reports, const BackendChoice& choice, const PolicyTable& table,
                               const HostFacts& host) {
    std::string out;
    for (const ProbeReport& r : reports) out += report_line(r) + "\n";
    std::vector<std::string> seen;   // the names the policy table gives that no report covers: not compiled in
    for (const VendorPolicy& p : table)
        for (const std::string& name : p.order) {
            const bool reported = std::any_of(reports.begin(), reports.end(), [&](const ProbeReport& r) { return r.name == name; });
            if (reported || std::find(seen.begin(), seen.end(), name) != seen.end()) continue;
            seen.push_back(name);
            out += name + ": not compiled in\n";
        }
    out += devices_text(reports);
    out += "host: physical cores " + std::to_string(host.physical_cores) + ", ISA " + host.isa +
           ", pinned RAM arena: " + (host.pinned_arena ? "yes" : "no") + "\n";
    if (!choice.name.empty()) {
        out += "auto would pick: " + choice.name + " (" + choice.device.name + ")\n";
    } else {
        // the refusal's first line follows the words, every reason has a line of its own under it
        const size_t nl = choice.error.find('\n');
        out += "auto would refuse: " + choice.error.substr(0, nl) + "\n";
        for (size_t at = nl; at != std::string::npos;) {
            const size_t next = choice.error.find('\n', at + 1);
            out += "  " + choice.error.substr(at + 1, next == std::string::npos ? std::string::npos : next - at - 1) + "\n";
            at = next;
        }
    }
    return out;
}

std::string no_model_text(const std::string& backend, const OpsSummary& ops, const std::string& needs) {
    std::string s = "backend " + backend + ": no model was started on it; ops implemented: " + std::to_string(ops.implemented) + "/" +
                    std::to_string(ops.total);
    if (!needs.empty()) s += "; a real pack still needs: " + needs;
    return s;
}

std::vector<std::string> workload_lines(const std::vector<ProbeReport>& reports, const Workload& w, int device) {
    std::vector<std::string> out;
    const std::string model = w.model.empty() ? std::string("the workload") : w.model;
    for (const ProbeReport& r : reports) {
        const int at = device >= 0 ? device : std::max(r.probed_device, 0);
        if (r.state != ProbeState::Available || at >= (int) r.devices.size()) {
            out.push_back(r.name + ": cannot run " + model + ": " + (r.state == ProbeState::Available ? "no device " + std::to_string(at) : r.reason));
            continue;
        }
        const std::string unmet = workload_unmet(w, r, r.devices[(size_t) at]);
        out.push_back(r.name + (unmet.empty() ? ": runs " + model : ": cannot run " + model + ": " + unmet));
    }
    return out;
}

bool parse_list_args(const std::vector<std::string>& args, ListRequest& out, std::string& error) {
    out = ListRequest{};
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto value = [&](std::string& into) {
            if (i + 1 >= args.size() || args[i + 1].rfind("--", 0) == 0) { error = a + " needs a value"; return false; }
            into = args[++i];
            return true;
        };
        if (a == "--model") { if (!value(out.model)) return false; }
        else if (a == "--device") { if (!value(out.device)) return false; }
        else if (a == "--backend-allow-unpaired") out.allow_unpaired = true;
        else { error = "--list-backends takes --model NAME, --device WORD and --backend-allow-unpaired, not " + a; return false; }
    }
    return true;
}

std::string list_backends_report(const ListRequest& request, const std::vector<BackendEntry>& entries, const ProbeFn& probe, const PolicyTable& table,
                                 const HostFacts& host, int& exit_code) {
    BackendBuilder builder;
    builder.probe_all(true).policy(table).allow_unpaired(request.allow_unpaired).device_selector(request.device);
    Workload w;
    if (!request.model.empty()) {
        std::string err;
        if (!workload_named(request.model, w, err)) { exit_code = 2; return "--model: " + err; }
        builder.workload(w);
    }
    const BackendChoice choice = builder.choose(entries, probe);
    if (!choice.error.empty() && choice.name.empty() && choice.log.size() == 1 && choice.log[0] == choice.error) {
        exit_code = 2;   // the device word was refused before any backend was probed
        return "--device: " + choice.error;
    }
    std::string out = list_backends_text(choice.reports, choice, table, host);
    if (!request.model.empty()) {
        out += "workload " + request.model + ":\n";
        for (const std::string& line : workload_lines(choice.reports, w)) out += "  " + line + "\n";
    }
    exit_code = list_backends_exit_code(choice.reports);
    return out;
}

int list_backends_exit_code(const std::vector<ProbeReport>& reports) {
    for (const ProbeReport& r : reports)
        if (r.state == ProbeState::Available && !r.devices.empty()) return 0;
    return 1;
}

}  // namespace basalt::backend
