// include/basalt/backend/builder.hpp - choosing the backend: the pure decision, and the builder that probes lazily.
//
// choose_backend is a pure function over probe reports, tested over stubs the way choose_gpus is. BackendBuilder gets
// the reports: for auto it lists every compiled backend, fixes the vendor, then probes fully in policy order and stops
// at the first that passes; a forced backend is probed alone; probe_all probes every one (--list-backends).
#pragma once

#include "basalt/backend/backend.hpp"
#include "basalt/backend/policy.hpp"
#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"
#include "basalt/backend/workload.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::backend {

inline constexpr const char* kBackendAuto = "auto";

struct BackendRequest {
    std::string want = kBackendAuto;  ///< "auto" or a registered name
    int device = 0;                   ///< index within the chosen backend
    bool probe_all = false;           ///< probe every backend, not only until one passes
    Workload workload;                ///< what the model needs; empty checks nothing
    std::string device_selector;      ///< an ordinal, a UUID prefix or a PCI address (selector.hpp); empty uses `device`
    bool allow_unpaired = false;      ///< a fallback may use a device that cannot be paired with the card chosen first (by ordinal), and the log says so
    /// The device was named by the user (a selector, or allow_cpu): only then may a device that is a CPU implementation of the API run the model. Without it such a device is
    /// refused with a plain message, because a list with only a CPU device may mean the graphics card's driver did not start, and the run would be on
    /// software without anyone having asked; and a list with both a card and a CPU device takes the card whatever the order.
    bool device_explicit = false;
};

struct BackendChoice {
    std::string name;                 ///< "" when refused
    DeviceDesc device;
    std::vector<std::string> log;     ///< one line per backend considered: chosen, skipped and why, or not probed
    std::string error;                ///< the refusal, every reason inside, one per line
    std::vector<ProbeReport> reports; ///< what the choice was made from, for the list
    Vendor vendor = Vendor::Other;    ///< the main vendor the policy order was read for
};

/// The vendor that picks the order: that of the device at `request.device` in the first backend listing one; a listed
/// Nvidia device wins when several vendors are present. Other when no backend lists a device.
Vendor main_vendor(const BackendRequest& request, const std::vector<ProbeReport>& reports);

/// The decision over reports already made. A name with no report is not compiled in; an Available report with no
/// device counts as Unavailable.
BackendChoice choose_backend(const BackendRequest& request, const std::vector<ProbeReport>& reports, const PolicyTable& table);

class BackendBuilder {
public:
    BackendBuilder& want(std::string name);
    BackendBuilder& device(int index);
    BackendBuilder& probe_all(bool all);
    BackendBuilder& workload(Workload w);
    BackendBuilder& allow_unpaired(bool allow);
    BackendBuilder& device_selector(std::string selector);
    /// The device is chosen on purpose, a CPU implementation included (what a selector does by itself): for our own tests and acceptance runs on lavapipe.
    BackendBuilder& allow_cpu(bool allow);
    BackendBuilder& policy(PolicyTable table);
    /// Probes through `probe` (the real one, or a stub in tests) and chooses by the policy table.
    BackendChoice choose(const std::vector<BackendEntry>& entries, const ProbeFn& probe) const;
    /// choose(), then opens the chosen device; the backend must outlive the device, so both are handed back.
    Outcome build(const std::vector<BackendEntry>& entries, const ProbeFn& probe, std::unique_ptr<Backend>& backend,
                  std::unique_ptr<Device>& device, BackendChoice& choice) const;

private:
    BackendRequest request_;
    PolicyTable policy_ = default_policy();
};

}  // namespace basalt::backend
