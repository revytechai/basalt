// src/backend/builder.cpp - choosing the backend: the pure decision over probe reports, and the lazy probing builder.
#include "basalt/backend/builder.hpp"

#include "basalt/backend/pairing.hpp"
#include "basalt/backend/selector.hpp"

#include <algorithm>
#include <utility>

namespace basalt::backend {

const char* probe_state_name(ProbeState s) {
    switch (s) {
    case ProbeState::Available: return "available";
    case ProbeState::Unavailable: return "unavailable";
    case ProbeState::NotCompiled: return "not compiled in";
    case ProbeState::NotProbed: return "not probed";
    }
    return "not probed";
}

namespace {

constexpr const char* kNoDevice = "probe reported available with no device";

std::string devices_text(size_t n) { return std::to_string(n) + (n == 1 ? " device" : " devices"); }

const ProbeReport* find_report(const std::vector<ProbeReport>& reports, const std::string& name) {
    for (const ProbeReport& r : reports)
        if (r.name == name) return &r;
    return nullptr;
}

Vendor vendor_of(const DeviceDesc& d) {
    return d.vendor != Vendor::Other || d.vendor_id == 0 ? d.vendor : vendor_of_id(d.vendor_id);
}

// the reports as the decision reads them: an Available report with no device is not available
std::vector<ProbeReport> normalized(const std::vector<ProbeReport>& reports) {
    std::vector<ProbeReport> out = reports;
    for (ProbeReport& r : out)
        if (r.state == ProbeState::Available && r.devices.empty()) {
            r.state = ProbeState::Unavailable;
            r.reason = kNoDevice;
        }
    return out;
}

// the card the request is about: the device at request.device of the first backend in the policy's order that lists one. A backend
// that cannot list any (a runtime with no card) leaves nothing to pair with, and the next one's card is the reference.
struct Reference {
    bool have = false;
    std::string backend;
    DeviceDesc device;
};

Reference reference_of(const BackendRequest& request, const std::vector<ProbeReport>& reports, const std::vector<std::string>& order) {
    Reference ref;
    for (const std::string& name : order) {
        const ProbeReport* r = find_report(reports, name);
        if (r == nullptr || request.device < 0 || request.device >= (int) r->devices.size()) continue;
        ref.have = true;
        ref.backend = name;
        ref.device = r->devices[(size_t) request.device];
        return ref;
    }
    return ref;
}

// what the choice makes of one backend's report
struct Verdict {
    bool ok = false;
    DeviceDesc device;       // the device it would run on
    std::string reason;      // why not, when not
    std::string note;        // what to log beside a choice: the pairing that put it on this card
};

std::string model_text(const Workload& w) { return w.model.empty() ? std::string("the workload") : w.model; }

// a CPU implementation of the API runs the model only when the user named the device. Only a CPU device offered may mean no graphics card with a Vulkan driver, or a card whose driver failed to start:
// we cannot tell which, so the message says both. (A list that also has a card is not that case: the card is taken, see preferred_device.)
std::string cpu_refusal(const std::string& backend, int index, const DeviceDesc& d, bool only_cpu_listed) {
    const std::string at = "device " + std::to_string(index) + " of " + backend + " is " + d.name + ", a CPU implementation of the API and not a graphics card. ";
    const std::string how = "To run on the CPU on purpose, name it with --device " + std::to_string(index);
    if (!only_cpu_listed) return at + "The list also has a graphics card: name it with --device, or the CPU as below. " + how;
    return at + "Only a CPU device was offered: either this machine has no graphics card with a Vulkan driver, or the card's driver failed to start (VK_LOADER_DEBUG=error shows why). " + how;
}
bool only_cpu(const std::vector<DeviceDesc>& devices) {
    for (const DeviceDesc& d : devices)
        if (d.kind != DeviceKind::Cpu) return false;
    return true;
}

// the first device that is not a CPU implementation when the one at `fallback` is one, else `fallback`: a card and lavapipe in one list take the card, whatever the order
int preferred_device(const std::vector<DeviceDesc>& devices, int fallback) {
    if (fallback < 0 || fallback >= (int) devices.size() || devices[(size_t) fallback].kind != DeviceKind::Cpu) return fallback;
    for (size_t i = 0; i < devices.size(); ++i)
        if (devices[i].kind != DeviceKind::Cpu) return (int) i;
    return fallback;
}

Verdict judge(const BackendRequest& request, const Reference& ref, const ProbeReport& r) {
    Verdict v;
    if (r.state != ProbeState::Available) {
        v.reason = r.state == ProbeState::NotProbed ? "not probed" : r.reason;
        return v;
    }
    int index = request.device;
    if (ref.have && ref.backend != r.name) {   // a fallback: the same physical card as the one the request is about
        const Pairing p = pair_devices({ref.device}, r.devices);
        if (p.b_of_a[0] >= 0) {
            index = p.b_of_a[0];
            v.note = "same card as " + ref.backend + " " + std::to_string(request.device) + ": " + ref.device.name + ", paired by " + pair_key_name(p.by[0]);
        } else if (request.allow_unpaired) {
            v.note = "unpaired with " + ref.backend + " " + std::to_string(request.device) + ": " + ref.device.name + ", device " + std::to_string(request.device) +
                     " used by ordinal because that is allowed";
        } else {
            v.reason = "no device pairs with " + ref.device.name + " of " + ref.backend + " (no matching device uuid or pci address)";
            return v;
        }
    }
    if (index < 0 || index >= (int) r.devices.size()) {
        v.reason = "device " + std::to_string(index) + " not found (" + devices_text(r.devices.size()) + ")";
        return v;
    }
    v.device = r.devices[(size_t) index];
    if (!request.device_explicit && v.device.kind == DeviceKind::Cpu) {
        v.reason = cpu_refusal(r.name, index, v.device, only_cpu(r.devices));
        return v;
    }
    const std::string unmet = request.workload.empty() ? std::string() : workload_unmet(request.workload, r, v.device);
    if (!unmet.empty()) {
        v.reason = "cannot run " + model_text(request.workload) + ": " + unmet;
        return v;
    }
    v.ok = true;
    return v;
}

// the request with its device selector resolved: the word names a card of the first backend in `order` that lists devices (the backend
// asked for when forced); the card's ordinal there becomes request.device. An empty selector leaves the request as it is.
bool resolve_request(BackendRequest& request, const std::vector<ProbeReport>& reports, const std::vector<std::string>& order, std::string& error) {
    if (request.device_selector.empty()) return true;
    for (const std::string& name : order) {
        const ProbeReport* r = find_report(reports, name);
        if (r == nullptr || r->devices.empty()) continue;
        const DeviceSelection sel = select_device(request.device_selector, r->devices);
        if (!sel.ok) { error = sel.error; return false; }
        request.device = sel.index;
        request.device_explicit = true;   // naming the device is the way to ask for a CPU implementation
        request.device_selector.clear();
        return true;
    }
    // say why each backend listed nothing, in its own words (a loader with no driver, a library that is not there, a backend not built in)
    error = "device " + request.device_selector + ": no backend lists a device to choose from";
    for (const std::string& name : order) {
        const ProbeReport* r = find_report(reports, name);
        if (r != nullptr && !r->reason.empty()) error += "; " + name + ": " + r->reason;
    }
    return false;
}

BackendChoice choose_forced(const BackendRequest& request, const std::vector<ProbeReport>& reports) {
    BackendChoice c;
    const std::string& name = request.want;
    const ProbeReport* r = find_report(reports, name);
    if (r == nullptr) {
        c.error = "backend " + name + ": not compiled in";
    } else if (r->state == ProbeState::Available && (request.device < 0 || request.device >= (int) r->devices.size())) {
        c.error = "backend " + name + ": device " + std::to_string(request.device) + " not found (" + devices_text(r->devices.size()) + ")";
    } else if (r->state == ProbeState::Available && !request.device_explicit && r->devices[(size_t) request.device].kind == DeviceKind::Cpu) {
        c.error = "backend " + name + ": " + cpu_refusal(name, request.device, r->devices[(size_t) request.device], only_cpu(r->devices));
    } else if (r->state == ProbeState::Available) {
        const std::string unmet = request.workload.empty() ? std::string() : workload_unmet(request.workload, *r, r->devices[(size_t) request.device]);
        if (!unmet.empty()) {
            c.error = "backend " + name + ": forced, cannot run " + model_text(request.workload) + ": " + unmet;
        } else {
            c.name = name;
            c.device = r->devices[(size_t) request.device];
            c.log.push_back(name + ": chosen (" + c.device.name + "), forced");
        }
    } else if (r->state == ProbeState::NotProbed) {
        c.error = "backend " + name + ": forced, not probed";
    } else {
        c.error = "backend " + name + ": forced, probe failed: " + r->reason;
    }
    if (c.name.empty()) c.log.push_back(c.error);
    return c;
}

}  // namespace

Vendor main_vendor(const BackendRequest& request, const std::vector<ProbeReport>& reports) {
    bool found = false;
    Vendor first = Vendor::Other;
    for (const ProbeReport& r : reports) {
        if (request.device < 0 || request.device >= (int) r.devices.size()) continue;
        const Vendor v = vendor_of(r.devices[(size_t) request.device]);
        if (v == Vendor::Nvidia) return v;
        if (!found) first = v;
        found = true;
    }
    return first;
}

namespace {

// the selector of an automatic choice names a card of the first backend (in the order of the vendor of the first listed device) that lists one; false with the reason in `c`
bool resolve_auto_selector(BackendRequest& request, const std::vector<ProbeReport>& reports, const PolicyTable& table, BackendChoice& c) {
    std::string why;
    std::vector<std::string> any;
    for (const ProbeReport& r : reports) any.push_back(r.name);
    const std::vector<std::string>& by_vendor = order_for(table, main_vendor(request, reports));
    std::vector<std::string> order = by_vendor;
    for (const std::string& n : any) if (std::find(order.begin(), order.end(), n) == order.end()) order.push_back(n);
    if (!resolve_request(request, reports, order, why)) { c.error = why; c.log.push_back(why); return false; }
    return true;
}

// one backend's turn in the policy order: chosen when none is yet and it can run, else a line in the log saying why not; `reasons` collects why the ones before it did not run
void consider_backend(const std::string& name, const BackendRequest& request, const Reference& ref, const std::vector<ProbeReport>& reports, BackendChoice& c, std::string& reasons) {
    const ProbeReport* r = find_report(reports, name);
    if (r == nullptr) {
        c.log.push_back(name + ": not compiled in");
        reasons += name + ": not compiled in\n";
        return;
    }
    const bool have_winner = !c.name.empty();
    const Verdict v = judge(request, ref, *r);
    if (!have_winner && v.ok) {
        c.name = name;
        c.device = v.device;
        c.log.push_back(name + ": chosen (" + c.device.name + ")");
        if (!v.note.empty()) c.log.push_back(name + ": " + v.note);
    } else if (have_winner && r->state == ProbeState::Unavailable) {
        c.log.push_back(name + ": unavailable, " + r->reason);
    } else if (have_winner && r->state == ProbeState::Available && request.probe_all) {
        c.log.push_back(name + ": available, " + c.name + " preferred" + (v.ok ? std::string() : "; " + v.reason));
    } else if (have_winner) {
        c.log.push_back(name + ": not probed, " + c.name + " preferred and available");
    } else if (r->state == ProbeState::Unavailable) {
        c.log.push_back(name + ": skipped, " + r->reason);
        reasons += name + ": " + r->reason + "\n";
    } else {
        c.log.push_back(name + ": skipped, " + v.reason);
        reasons += name + ": " + v.reason + "\n";
    }
}

// no backend ran: the error names the vendor and what each backend said
void explain_no_backend(const std::vector<ProbeReport>& reports, const std::vector<std::string>& order, BackendChoice& c, std::string reasons) {
    // a compiled backend the vendor's order does not name still says why it did not run
    for (const ProbeReport& r : reports)
        if (std::find(order.begin(), order.end(), r.name) == order.end() && r.state == ProbeState::Unavailable)
            reasons += r.name + ": " + r.reason + "\n";
    c.error = std::string("no backend can run on ") + vendor_name(c.vendor) + " devices\n" + reasons;
    if (!c.error.empty() && c.error.back() == '\n') c.error.pop_back();
}

}  // namespace

BackendChoice choose_backend(const BackendRequest& asked, const std::vector<ProbeReport>& raw, const PolicyTable& table) {
    const std::vector<ProbeReport> reports = normalized(raw);
    BackendRequest request = asked;
    BackendChoice c;
    if (request.want != kBackendAuto) {
        std::string why;
        if (!resolve_request(request, reports, {request.want}, why)) { c.error = why; c.log.push_back(why); c.reports = reports; return c; }
        c = choose_forced(request, reports);
        c.reports = reports;
        return c;
    }
    c.reports = reports;
    if (!resolve_auto_selector(request, reports, table, c)) return c;
    c.vendor = main_vendor(request, reports);
    const std::vector<std::string>& order = order_for(table, c.vendor);
    std::string reasons;   // one line per backend that did not run, in policy order
    const Reference ref = reference_of(request, reports, order);
    for (const std::string& name : order) consider_backend(name, request, ref, reports, c, reasons);
    if (c.name.empty()) explain_no_backend(reports, order, c, reasons);
    return c;
}

BackendBuilder& BackendBuilder::want(std::string name) { request_.want = std::move(name); return *this; }
BackendBuilder& BackendBuilder::device(int index) { request_.device = index; return *this; }
BackendBuilder& BackendBuilder::probe_all(bool all) { request_.probe_all = all; return *this; }
BackendBuilder& BackendBuilder::workload(Workload w) { request_.workload = std::move(w); return *this; }
BackendBuilder& BackendBuilder::device_selector(std::string selector) { request_.device_selector = std::move(selector); return *this; }
BackendBuilder& BackendBuilder::allow_unpaired(bool allow) { request_.allow_unpaired = allow; return *this; }
BackendBuilder& BackendBuilder::allow_cpu(bool allow) { request_.device_explicit = allow; return *this; }
BackendBuilder& BackendBuilder::policy(PolicyTable table) { policy_ = std::move(table); return *this; }

namespace {

ProbeReport full_probe(const ProbeFn& probe, const std::string& name, int device) {
    ProbeReport r = probe(name, device, ProbeLevel::Full);
    r.name = name;
    return r;
}

// a forced backend is probed alone, whatever the vendor; the selector is read on its own devices
BackendChoice choose_forced_entry(BackendRequest request, const std::vector<BackendEntry>& entries, const ProbeFn& probe, const PolicyTable& policy) {
    std::vector<ProbeReport> reports;
    for (const BackendEntry& e : entries) {
        if (request.want != e.name) continue;
        if (!request.device_selector.empty()) {
            ProbeReport listed = probe(e.name, request.device, ProbeLevel::Enumerate);
            listed.name = e.name;
            std::string why;
            if (listed.state != ProbeState::Unavailable && !resolve_request(request, {listed}, {e.name}, why)) {
                BackendChoice c;
                c.error = why;
                c.log.push_back(why);
                return c;
            }
        }
        ProbeReport full = full_probe(probe, e.name, request.device);
        if (!request.device_explicit) {   // a card and a CPU device in one list: the card, whatever the order (the report lists the devices: probed again at the card's index)
            const int card = preferred_device(full.devices, request.device);
            if (card != request.device) {
                request.device = card;
                full = full_probe(probe, e.name, card);
            }
        }
        reports.push_back(std::move(full));
    }
    return choose_backend(request, reports, policy);
}

// every compiled backend listed: cheap, and the vendor orders the rest
std::vector<ProbeReport> list_entries(const std::vector<BackendEntry>& entries, int device, const ProbeFn& probe) {
    std::vector<ProbeReport> reports;
    for (const BackendEntry& e : entries) {
        ProbeReport r = probe(e.name, device, ProbeLevel::Enumerate);
        r.name = e.name;
        reports.push_back(std::move(r));
    }
    return reports;
}

// the selector resolved against what the listing finds; false with the reason in `bad`
bool resolve_listed_selector(BackendRequest& request, const std::vector<BackendEntry>& entries, const PolicyTable& policy, const std::vector<ProbeReport>& reports, BackendChoice& bad) {
    std::string why;
    std::vector<std::string> order = order_for(policy, main_vendor(request, reports));
    for (const BackendEntry& e : entries) if (std::find(order.begin(), order.end(), e.name) == order.end()) order.push_back(e.name);
    if (resolve_request(request, reports, order, why)) return true;
    bad.error = why;
    bad.log.push_back(why);
    bad.reports = reports;
    return false;
}

// the names in policy order (or all of them) are probed fully until one can run the model
void probe_until_one_works(const BackendRequest& request, const std::vector<BackendEntry>& entries, const ProbeFn& probe, const std::vector<std::string>& order,
                           std::vector<ProbeReport>& reports) {
    std::vector<std::string> run;   // the names to probe fully
    if (request.probe_all) {
        for (const BackendEntry& e : entries) run.push_back(e.name);
    } else {
        run = order;
    }
    const Reference ref = reference_of(request, reports, order);
    for (const std::string& name : run) {
        auto it = std::find_if(reports.begin(), reports.end(), [&](const ProbeReport& r) { return r.name == name; });
        if (it == reports.end() || it->state == ProbeState::Unavailable) continue;   // not compiled, or it could not even list
        int device = request.device;   // the card of the reference, on this backend's own numbering
        if (ref.have && ref.backend != name) {
            const Pairing p = pair_devices({ref.device}, it->devices);
            if (p.b_of_a[0] >= 0) device = p.b_of_a[0];
        }
        *it = full_probe(probe, name, device);
        const bool works = judge(request, ref, *it).ok;   // a backend that passes its probe but cannot run the model does not stop the search
        if (works && !request.probe_all) break;
    }
}

}  // namespace

BackendChoice BackendBuilder::choose(const std::vector<BackendEntry>& entries, const ProbeFn& probe) const {
    BackendRequest request = request_;   // the selector resolved against what the listing finds
    request.device_explicit = request.device_explicit || !request.device_selector.empty();   // naming the device is the way to ask for a CPU device
    if (request.want != kBackendAuto) return choose_forced_entry(request, entries, probe, policy_);
    std::vector<ProbeReport> reports = list_entries(entries, request.device, probe);
    BackendChoice bad;
    if (!resolve_listed_selector(request, entries, policy_, reports, bad)) return bad;
    if (!request.device_explicit) {   // no card listed by another backend: the Vulkan list's first device that is not a CPU implementation, if it has one
        const ProbeReport* vk = nullptr;
        bool others = false;
        for (const ProbeReport& r : reports) {
            if (r.name == kBackendVulkan) vk = &r;
            else if (!r.devices.empty()) others = true;
        }
        if (vk != nullptr && !others) request.device = preferred_device(vk->devices, request.device);
    }
    probe_until_one_works(request, entries, probe, order_for(policy_, main_vendor(request, reports)), reports);
    return choose_backend(request, reports, policy_);
}

Outcome BackendBuilder::build(const std::vector<BackendEntry>& entries, const ProbeFn& probe, std::unique_ptr<Backend>& backend,
                              std::unique_ptr<Device>& device, BackendChoice& choice) const {
    choice = choose(entries, probe);
    if (choice.name.empty()) return {false, choice.error};
    for (const BackendEntry& e : entries) {
        if (choice.name != e.name) continue;
        backend = e.make();
        if (!backend) return {false, "backend " + choice.name + ": no constructor result"};
        const Outcome o = backend->open(choice.device.index, device);
        if (!o.ok) return {false, "backend " + choice.name + ": open failed: " + o.why};
        return {};
    }
    return {false, "backend " + choice.name + ": not compiled in"};
}

}  // namespace basalt::backend
