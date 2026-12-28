// tests/backend/probe_test.cpp - the probe over a host fake: a working backend is Available with a measured round trip, and
// each stage that can fail is named in the reason with the backend's own text.
#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"

#include "fake_backend.hpp"
#include "ops_account.hpp"

#include <cstdio>
#include <string>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

static ProbeReport run(fake::Faults f, ProbeLevel level = ProbeLevel::Full, int device = 0) {
    fake::FakeBackend b(f);
    return probe_backend(b, device, level);
}

int main() {
    {   // a working backend
        const ProbeReport r = run({});
        CHECK(r.state == ProbeState::Available);
        CHECK(r.devices.size() == 1 && r.probed_device == 0 && r.name == "fake");
        CHECK(r.ops.implemented == 1 && r.ops.total == (int) op_table_names().size());   // the fake fills one op of the table
        CHECK(r.ops.note.empty());
        fake::FakeBackend noted;
        noted.note = "its models run elsewhere";
        CHECK(probe_backend(noted, 0, ProbeLevel::Full).ops.note == noted.note);   // the backend's word on the ops it lacks reaches the report
    }
    {   // listing alone makes no device: NotProbed, with the device
        const ProbeReport r = run({}, ProbeLevel::Enumerate);
        CHECK(r.state == ProbeState::NotProbed && r.devices.size() == 1 && r.probed_device == -1);
    }
    {   // each stage names itself
        fake::Faults f;
        f.enumerate_fails = true;
        ProbeReport r = run(f);
        CHECK(r.state == ProbeState::Unavailable && r.reason == "loader: no driver found" && r.devices.empty());
        f = {};
        f.open_fails = true;
        r = run(f);
        CHECK(r.state == ProbeState::Unavailable && r.reason == "open: device lost");
        f = {};
        f.no_scale = true;
        r = run(f);
        CHECK(r.state == ProbeState::Unavailable && has(r.reason, "scale: not implemented"));
        f = {};
        f.alloc_fails = true;
        r = run(f);
        CHECK(r.state == ProbeState::Unavailable && r.reason == "alloc: out of memory");
        f = {};
        f.upload_fails = true;
        r = run(f);
        CHECK(r.state == ProbeState::Unavailable && r.reason == "upload: copy refused");
    }
    {   // a stage that fails behind queued work: the device is done with the buffer before it is freed
        std::vector<std::string> calls;
        fake::Faults f;
        f.scale_fails = true;
        f.calls = &calls;
        const ProbeReport r = run(f);
        CHECK(r.state == ProbeState::Unavailable && r.reason == "scale: launch refused");
        CHECK((calls == std::vector<std::string>{"upload", "sync", "free"}));
    }
    {   // a wrong result is caught, and the first wrong element is named (not just "something differs")
        fake::Faults f;
        f.corrupt_element = 17;
        const ProbeReport r = run(f);
        CHECK(r.state == ProbeState::Unavailable);
        CHECK(has(r.reason, "round trip: element 17 is 35.000000, expected 34.000000"));
    }
    {   // a device index the backend does not list
        const ProbeReport r = run({}, ProbeLevel::Full, 3);
        CHECK(r.state == ProbeState::Unavailable && has(r.reason, "device 3 not found (1 listed)"));
    }
    {   // a backend that lists no device cannot pass
        fake::Faults f;
        f.no_devices = true;
        const ProbeReport r = run(f);
        CHECK(r.state == ProbeState::Unavailable);
    }
    {   // by name through the registry; a name nobody registered is NotCompiled
        clear_backends();
        register_backend({"fake", [] { return std::unique_ptr<Backend>(std::make_unique<fake::FakeBackend>()); }});
        CHECK(probe_registered("fake", 0, ProbeLevel::Full).state == ProbeState::Available);
        CHECK(probe_registered("nothing", 0, ProbeLevel::Full).state == ProbeState::NotCompiled);
        clear_backends();
    }
    if (g_fail == 0) std::printf("probe_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
