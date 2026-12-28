// tests/backend/cuda_probe_test.cpp - the CUDA backend on a real device: its probe passes with a bit-exact round trip, the
// device is NVIDIA's, and each op the table fills agrees with a host reference. A host with no CUDA device skips (77).
//
//   cuda_probe_test                  the assertions
//   cuda_probe_test --expect-unified also asserts caps.unified_memory (an integrated GPU: GB10)
//   cuda_probe_test --red            the red step: asserts the probe is Unavailable, which must FAIL where a device works
#include "basalt/backend/probe.hpp"
#include "basalt/backend/registry.hpp"
#include "ops_account.hpp"

#include "basalt/platform/clock.hpp"

#include <future>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static constexpr int kSkip = 77;

// the device, with a buffer per vector of floats; every op runs on the one queue
struct Rig {
    std::unique_ptr<Backend> backend;
    std::unique_ptr<Device> dev;
    Span put(const std::vector<float>& v) {
        Span s;
        s.count = v.size();
        s.dtype = Dtype::F32;
        CHECK(dev->alloc(v.size() * sizeof(float), false, s.buf).ok);
        CHECK(dev->upload(s.buf, 0, v.data(), v.size() * sizeof(float), dev->queue()).ok);
        return s;
    }
    std::vector<float> get(const Span& s) {
        std::vector<float> v(s.count);
        CHECK(dev->sync().ok);
        CHECK(dev->download(s.buf, 0, v.data(), v.size() * sizeof(float), dev->queue()).ok);
        return v;
    }
};

static bool near(float a, float b, float rel) { return std::fabs(a - b) <= rel * std::fmax(1.0f, std::fabs(b)); }

/// What the adapter fills and lacks, counted from the vocabulary.
static void case_ops_account(Rig& rig, const ProbeReport& r) {
    Device& d = *rig.dev;
    const OpTable& t = d.ops();
    const OpsAccount have = account_ops(t);
    CHECK(have.problem.empty());
    CHECK(have.total == r.ops.total && have.filled == r.ops.implemented && have.missing == r.ops.missing);
    std::printf("cuda ops: %d of %d filled, %d missing\n", have.filled, have.total, (int) have.missing.size());
    for (const char* ran : {"scale", "mul", "add", "silu", "rms_norm_rows", "matmul"})
        CHECK(std::find(have.missing.begin(), have.missing.end(), ran) == have.missing.end());
}

/// The elementwise ops against the host.
static void case_elementwise(Rig& rig) {
    Device& d = *rig.dev;
    Queue& q = d.queue();
    const OpTable& t = d.ops();
    std::vector<float> x(257), y(257);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = 0.01f * (float) i - 1.0f; y[i] = 0.5f + 0.002f * (float) i; }
    Span a = rig.put(x), b = rig.put(y);
    CHECK(t.scale(d, q, a, 3.0f).ok);
    auto got = rig.get(a);
    for (size_t i = 0; i < x.size(); ++i) CHECK(got[i] == x[i] * 3.0f);
    CHECK(t.mul(d, q, a, b).ok);
    got = rig.get(a);
    for (size_t i = 0; i < x.size(); ++i) CHECK(near(got[i], x[i] * 3.0f * y[i], 1e-6f));
    CHECK(t.add(d, q, a, b).ok);
    got = rig.get(a);
    for (size_t i = 0; i < x.size(); ++i) CHECK(near(got[i], x[i] * 3.0f * y[i] + y[i], 1e-5f));
    Span c = rig.put(x);
    CHECK(t.silu(d, q, c).ok);
    got = rig.get(c);
    for (size_t i = 0; i < x.size(); ++i) CHECK(near(got[i], x[i] / (1.0f + std::exp(-x[i])), 1e-5f));
    CHECK(!t.scale(d, q, Span{}, 2.0f).ok);   // an unallocated span is refused with a reason, not a crash
}

/// The row norm against the host.
static void case_rms_norm(Rig& rig) {
    Device& d = *rig.dev;
    Queue& q = d.queue();
    const OpTable& t = d.ops();
    const int rows = 3, n = 16;
    std::vector<float> x(rows * n), w(n), want(rows * n);
    for (int i = 0; i < rows * n; ++i) x[i] = std::sin(0.3f * (float) i) + 0.2f;
    for (int i = 0; i < n; ++i) w[i] = 1.0f + 0.05f * (float) i;
    const float eps = 1e-6f;
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += (double) x[r * n + i] * x[r * n + i];
        const float scale = 1.0f / std::sqrt((float) (ss / n) + eps);
        for (int i = 0; i < n; ++i) want[r * n + i] = x[r * n + i] * scale * w[i];
    }
    Span sx = rig.put(x), sw = rig.put(w), so = rig.put(std::vector<float>(rows * n));
    CHECK(t.rms_norm_rows(d, q, sx, sw, rows, n, eps, so).ok);
    const auto got = rig.get(so);
    for (int i = 0; i < rows * n; ++i) CHECK(near(got[i], want[i], 1e-4f));
    CHECK(!t.rms_norm_rows(d, q, sx, sw, rows, 18, eps, so).ok);   // a width that is not a multiple of 4 is refused
}

/// The matmul against the host.
static void case_matmul(Rig& rig) {
    Device& d = *rig.dev;
    Queue& q = d.queue();
    const OpTable& t = d.ops();
    const int M = 5, N = 7, K = 9;
    std::vector<float> A(M * K), B(N * K), want(M * N);
    for (int i = 0; i < M * K; ++i) A[i] = 0.1f * (float) ((i * 7) % 11) - 0.4f;
    for (int i = 0; i < N * K; ++i) B[i] = 0.1f * (float) ((i * 5) % 13) - 0.6f;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float acc = 0;
            for (int k = 0; k < K; ++k) acc += A[m * K + k] * B[n * K + k];
            want[m * N + n] = acc;
        }
    Span sa = rig.put(A), sb = rig.put(B), sc = rig.put(std::vector<float>(M * N));
    CHECK(t.matmul(d, q, MatmulArgs{.a = sa, .b = sb, .c = sc, .M = M, .N = N, .K = K, .acc = Dtype::F32}).ok);
    const auto got = rig.get(sc);
    for (int i = 0; i < M * N; ++i) CHECK(near(got[i], want[i], 1e-5f));
    CHECK(!t.matmul(d, q, MatmulArgs{.a = sa, .b = sb, .c = sc, .M = M, .N = N, .K = K, .acc = Dtype::F16}).ok);
}

/// An event recorded on the queue completes after the work before it.
static void case_event(Device& d, Queue& q) {
    std::unique_ptr<Event> ev;
    CHECK(d.record(q, ev).ok && ev);
    if (ev) {
        CHECK(ev->wait().ok);
        CHECK(ev->ready());
    }
}

/// The three priorities make queues that run; a fill writes its pattern into its range alone, and a range off the grid or past the end is refused.
static void case_priorities_and_fill(Device& d) {
    constexpr int kValues = 64, kFrom = 8, kCount = 16;
    for (const QueuePriority p : {QueuePriority::Normal, QueuePriority::Low, QueuePriority::High}) {
        std::unique_ptr<Queue> q;
        CHECK(d.make_queue(q, p).ok && q);
        if (!q) continue;
        std::vector<uint32_t> values((size_t) kValues, 7u);
        Buffer b;
        CHECK(d.alloc(kValues * 4, false, b).ok && d.upload(b, 0, values.data(), kValues * 4, *q).ok);
        CHECK(d.fill_async(*q, b, kFrom * 4, kCount * 4, 0xA5A5F00Du).ok);
        CHECK(!d.fill_async(*q, b, 2, 4, 0).ok && !d.fill_async(*q, b, 0, 6, 0).ok && !d.fill_async(*q, b, (kValues - 1) * 4, 8, 0).ok);
        CHECK(d.download(b, 0, values.data(), kValues * 4, *q).ok);
        for (int i = 0; i < kValues; ++i) CHECK(values[(size_t) i] == (i >= kFrom && i < kFrom + kCount ? 0xA5A5F00Du : 7u));
        d.free(b);
    }
}

/// A bounded wait on work held by the host ends at its bound and names it; once the host lets go, it succeeds.
static void case_bounded_wait(Device& d) {
    constexpr uint64_t kShortNs = 20'000'000, kLongNs = 5'000'000'000;
    std::unique_ptr<Queue> q;
    std::unique_ptr<Event> gate, behind;
    CHECK(d.make_queue(q).ok && d.signal_from_host(*q, gate).ok && d.record(*q, behind).ok);
    if (!gate || !behind) return;
    const Outcome early = behind->wait_for(kShortNs);
    CHECK(!early.ok && early.why.find(std::to_string(kShortNs)) != std::string::npos);
    CHECK(gate->fire().ok);
    CHECK(behind->wait_for(kLongNs).ok && behind->ready());
}

// sync() is about every queue of the device; and a host event that is let go unfired does not hold its queue for ever
static void case_sync_and_a_dropped_host_event(Device& d) {
    std::unique_ptr<Queue> other;
    std::unique_ptr<Event> gate, behind;
    CHECK(d.make_queue(other).ok && d.signal_from_host(*other, gate).ok && d.record(*other, behind).ok);
    if (!behind) return;
    CHECK(!behind->ready());   // the queue waits for the host
    // the device's own queue is idle: a sync() that waited for it alone would return while the gate is closed
    std::future<bool> synced = std::async(std::launch::async, [&] { return d.sync().ok; });
    const bool waits = synced.wait_for(std::chrono::milliseconds(300)) == std::future_status::timeout;
    gate.reset();              // let go, never fired
    CHECK(waits);              // sync() did not return while another queue of the device had work
    CHECK(synced.get());
    CHECK(behind->ready());    // the other queue is done too when sync() returns
}

int main(int argc, char** argv) {
    bool red = false, expect_unified = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--red") == 0) red = true;
        if (std::strcmp(argv[i], "--expect-unified") == 0) expect_unified = true;
    }
    register_builtin_backends();
    if (find_backend("cuda") == nullptr) {
        std::printf("cuda_probe_test: this build has no cuda backend\n");
        return kSkip;
    }
    const ProbeReport listed = probe_registered("cuda", 0, ProbeLevel::Enumerate);
    if (listed.state == ProbeState::Unavailable) {
        std::printf("cuda_probe_test: no CUDA device here (%s)\n", listed.reason.c_str());
        return kSkip;
    }
    const ProbeReport r = probe_registered("cuda", 0, ProbeLevel::Full);
    std::printf("cuda probe: %s%s%s; device %s; round trip %.2f ms\n", probe_state_name(r.state), r.reason.empty() ? "" : ", ",
                r.reason.c_str(), r.devices.empty() ? "none" : r.devices[0].name.c_str(), r.round_trip_ms);
    if (red) {   // the red step: a working device makes this assertion fail
        CHECK(r.state == ProbeState::Unavailable);
        return g_fail == 0 ? 0 : 1;
    }
    CHECK(r.state == ProbeState::Available);
    CHECK(!r.devices.empty() && r.devices[0].vendor == Vendor::Nvidia);
    if (!r.devices.empty()) {
        CHECK(!r.devices[0].name.empty() && !r.devices[0].bus_id.empty());
        CHECK(r.devices[0].caps.total_bytes > 0 && r.devices[0].caps.subgroup_size == 32);
        if (expect_unified) CHECK(r.devices[0].caps.unified_memory);
    }
    // how many ops the table lacks is not written here: the table grows with every pass. The probe's count is checked against the
    // table's own vocabulary and against the table of the opened device (below).
    CHECK(r.ops.total == (int) op_table_names().size());
    CHECK(r.ops.implemented + (int) r.ops.missing.size() == r.ops.total);
    if (r.state != ProbeState::Available) return 1;

    Rig rig;
    rig.backend = find_backend("cuda")->make();
    CHECK(rig.backend->open(0, rig.dev).ok);
    if (!rig.dev) return 1;
    Device& d = *rig.dev;
    Queue& q = d.queue();
    case_ops_account(rig, r);
    case_elementwise(rig);
    case_rms_norm(rig);
    case_matmul(rig);
    case_event(d, q);
    case_priorities_and_fill(d);
    case_bounded_wait(d);
    case_sync_and_a_dropped_host_event(d);
    if (g_fail == 0) std::printf("cuda_probe_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
