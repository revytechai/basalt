// src/backend/workload.cpp - the workload check.
#include "basalt/backend/workload.hpp"

#include "size_text.hpp"

#include <algorithm>

namespace basalt::backend {

namespace {

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += (s.empty() ? "" : ", ") + x;
    return s;
}

}  // namespace

bool workload_named(const std::string& name, Workload& out, std::string& error) {
    // the first synthetic decoder: f16 weights through matmul, so matvec is not among its ops
    const std::vector<std::string> first = {"scale", "add", "mul", "silu", "rms_norm_rows", "softmax_rows", "matmul"};
    // the second: what a real decoder step uses
    std::vector<std::string> step = {"rms_norm_rows", "add", "matvec_q8_0", "rope", "kv_write", "attention", "add_rms_norm", "swiglu", "embed_gather", "argmax"};
    std::vector<std::string> pack = step;
    pack.push_back("sample");
    struct Known { const char* name; std::vector<std::string> ops, formats; };
    const std::vector<Known> known = {{"toy", first, {"f32", "f16"}}, {"toy-q8", step, {"f32", "f16", "q8_0", "i32"}}, {"dense-lite", pack, {"f32", "f16", "q8_0", "i32"}}};
    for (const Known& k : known)
        if (name == k.name) {
            out = Workload{};
            out.model = k.name;
            out.ops = k.ops;
            out.formats = k.formats;
            return true;
        }
    error = "no workload named '" + name + "'; the known ones are:";
    for (const Known& k : known) error += std::string(" ") + k.name;
    error += " (a model pack will declare its own needs once the model adapter exists)";
    return false;
}

std::string workload_unmet(const Workload& w, const ProbeReport& report, const DeviceDesc& device) {
    std::vector<std::string> parts;
    std::vector<std::string> ops;
    for (const std::string& op : w.ops) {
        // a table the report does not describe (no ops counted) fills nothing; an op the table has no field for is missing too
        const bool listed_missing = std::find(report.ops.missing.begin(), report.ops.missing.end(), op) != report.ops.missing.end();
        const std::vector<std::string>& known = op_table_names();
        const bool in_table = std::find(known.begin(), known.end(), op) != known.end();
        if (report.ops.total == 0 || listed_missing || !in_table) ops.push_back(op);
    }
    if (!ops.empty()) parts.push_back("missing ops: " + join(ops));
    std::vector<std::string> formats;
    for (const std::string& f : w.formats)
        if (std::find(report.formats.begin(), report.formats.end(), f) == report.formats.end()) formats.push_back(f);
    if (!formats.empty()) parts.push_back("missing formats: " + join(formats));
    if (w.device_bytes != 0) {
        const Capabilities& c = device.caps;
        const uint64_t have = c.free_source != FreeBytesSource::Unknown ? c.free_bytes : c.total_bytes;
        const bool known = c.free_source != FreeBytesSource::Unknown || c.total_bytes != 0;
        if (known && have < w.device_bytes) parts.push_back("device memory: needs " + size_text(w.device_bytes) + ", has " + size_text(have));
    }
    std::string s;
    for (const std::string& p : parts) s += (s.empty() ? "" : "; ") + p;
    return s;
}

}  // namespace basalt::backend
