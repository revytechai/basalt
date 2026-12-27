// tests/offload/layer_ring_vulkan_test.cpp - the layer ring on a real Vulkan device (lavapipe in the host build): a synthetic dense stack of
// six layers (x <- silu(W x), 64 wide) runs through rings of every shape (slots 1 to 6, a resident prefix of 0, 2 and 6, pinned and filled
// sources, direct writes where the device allows them) and the output of every pass is bit for bit the all-resident run's, since the shaders
// and the bytes are the same. Then the ceiling report on this device: measured bus, labelled CI stand-in when the device is a software one.
#include "basalt/offload/layer_ring.hpp"
#include "vulkan_test.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace vkt;
using namespace basalt::offload;

namespace {

constexpr int kLayers = 6, kWidth = 64, kPasses = 4;
constexpr uint64_t kLayerBytes = (uint64_t) kWidth * kWidth * sizeof(float);

std::vector<std::vector<float>> make_weights() {
    std::vector<std::vector<float>> w;
    for (int l = 0; l < kLayers; ++l) w.push_back(random_floats((size_t) kWidth * kWidth, -0.25f, 0.25f, 500 + (uint32_t) l));
    return w;
}

class FillSource : public LayerSource {
public:
    explicit FillSource(const std::vector<std::vector<float>>& w) : w_(w) {}
    Outcome fill(int layer, uint8_t* dst, uint64_t bytes) override {
        if (bytes != kLayerBytes) return {false, "wrong size"};
        std::memcpy(dst, w_[(size_t) layer].data(), bytes);
        return {};
    }
private:
    const std::vector<std::vector<float>>& w_;
};

class PinnedSource : public LayerSource {
public:
    PinnedSource(Device& dev, const std::vector<std::vector<float>>& w) : dev_(dev) {
        for (const auto& v : w) {
            HostBuffer h;
            const Outcome o = dev.alloc_host(kLayerBytes, h);
            if (!o.ok) { std::printf("FAIL: alloc_host: %s\n", o.why.c_str()); ++g_fail; return; }
            std::memcpy(h.ptr, v.data(), kLayerBytes);
            bufs_.push_back(h);
        }
    }
    ~PinnedSource() override {
        dev_.sync();
        for (HostBuffer& h : bufs_) dev_.free_host(h);
    }
    bool pinned(int layer, HostBuffer& buf, uint64_t& offset) override {
        if ((size_t) layer >= bufs_.size()) return false;
        buf = bufs_[(size_t) layer];
        offset = 0;
        return true;
    }
private:
    Device& dev_;
    std::vector<HostBuffer> bufs_;
};

struct Config { const char* name; int slots, resident; bool pinned; RingDirect direct; };

// the output of each pass, or empty with a failure printed
std::vector<std::vector<float>> run(Device& dev, const Config& c, const std::vector<std::vector<float>>& w, LayerRingPlan* plan_out, RingCounters* counters_out) {
    std::vector<std::vector<float>> outs;
    FillSource fill(w);
    PinnedSource pinned(dev, w);
    LayerSource& src = c.pinned ? static_cast<LayerSource&>(pinned) : static_cast<LayerSource&>(fill);
    LayerRing ring(dev);
    LayerRingOptions opt;
    opt.slots = c.slots;
    opt.resident_layers = c.resident;
    opt.budget_bytes = c.resident >= kLayers ? 0 : (uint64_t) (c.resident + c.slots) * kLayerBytes;
    opt.direct = c.direct;
    Outcome o = ring.open(std::vector<uint64_t>(kLayers, kLayerBytes), src, opt);
    if (!o.ok) {
        std::printf("FAIL: %s: open: %s\n", c.name, o.why.c_str());
        ++g_fail;
        return outs;
    }
    if (plan_out) *plan_out = ring.plan();
    Span a = upload_floats(dev, std::vector<float>(kWidth, 0.0f)), b = upload_floats(dev, std::vector<float>(kWidth, 0.0f));
    for (int p = 0; p < kPasses; ++p) {
        const std::vector<float> x = random_floats(kWidth, -1.0f, 1.0f, 900 + (uint32_t) p);
        if (!dev.upload(a.buf, 0, x.data(), kWidth * sizeof(float), dev.queue()).ok) { ++g_fail; return outs; }
        Span in = a, out = b;
        for (int l = 0; l < kLayers; ++l) {
            Buffer wb;
            o = ring.acquire(l, wb);
            if (o.ok) {
                Span ws;
                ws.buf = wb;
                ws.count = (uint64_t) kWidth * kWidth;
                o = dev.ops().matvec(dev, dev.queue(), ws, in, out, kWidth, kWidth);
                if (o.ok) o = dev.ops().silu(dev, dev.queue(), out);
                const Outcome r = ring.release(l);
                if (o.ok) o = r;
            }
            if (!o.ok) {
                std::printf("FAIL: %s: pass %d layer %d: %s\n", c.name, p, l, o.why.c_str());
                ++g_fail;
                dev.sync();
                return outs;
            }
            std::swap(in, out);
        }
        outs.push_back(download_floats(dev, in));
    }
    dev.sync();
    if (counters_out) *counters_out = ring.counters();
    dev.free(a.buf);
    dev.free(b.buf);
    return outs;
}

}  // namespace

using Passes = std::vector<std::vector<float>>;

// every ring shape: its output is the all-resident run's, bit for bit, and it really streamed
static void test_ring_shapes(Device& dev, const Passes& w, const Passes& ref) {
    std::vector<Config> configs;
    for (const bool pinned : {true, false})
        for (const int resident : {0, 2})
            for (int slots = 1; slots <= kLayers - resident; ++slots) configs.push_back({pinned ? "pinned" : "filled", slots, resident, pinned, RingDirect::Off});
    for (const Config& c : configs) {
        LayerRingPlan plan;
        RingCounters counters;
        const std::vector<std::vector<float>> got = run(dev, c, w, &plan, &counters);
        char label[96];
        std::snprintf(label, sizeof label, "%s, %d resident, %d slots", c.name, c.resident, c.slots);
        CHECK_MSG(got.size() == ref.size(), "%s: %zu passes", label, got.size());
        bool same = got.size() == ref.size();
        for (size_t p = 0; same && p < got.size(); ++p) same = std::memcmp(got[p].data(), ref[p].data(), kWidth * sizeof(float)) == 0;
        CHECK_MSG(same, "%s: the output is not the all-resident run's, bit for bit", label);
        CHECK_MSG(plan.resident == c.resident && plan.slots == c.slots && !plan.direct, "%s: plan %d/%d", label, plan.resident, plan.slots);
        // more layers than slots: the ring really streamed (a copy per streamed layer per pass, and the waits of both chains)
        CHECK_MSG(counters.copies >= (uint64_t) (kLayers - c.resident) * kPasses + (uint64_t) c.resident, "%s: %llu copies", label, (unsigned long long) counters.copies);
        CHECK(counters.compute_waits > 0 && counters.landed_waits > 0);
        std::printf("%s: bit-identical over %d passes (%llu copies, %llu compute waits, %llu landing waits)\n", label, kPasses, (unsigned long long) counters.copies,
                    (unsigned long long) counters.compute_waits, (unsigned long long) counters.landed_waits);
    }

}

// the direct path, where the device has host-visible device-local memory that holds the ring
static void test_direct_path(Device& dev, const Passes& w, const Passes& ref) {
    std::printf("host-visible device memory: %llu B\n", (unsigned long long) dev.desc().caps.host_visible_device_bytes);
    for (const bool pinned : {true, false}) {
        const Config c{pinned ? "direct, pinned" : "direct, filled", 2, 2, pinned, RingDirect::Auto};
        LayerRingPlan plan;
        RingCounters counters;
        const std::vector<std::vector<float>> got = run(dev, c, w, &plan, &counters);
        bool same = got.size() == ref.size();
        for (size_t p = 0; same && p < got.size(); ++p) same = std::memcmp(got[p].data(), ref[p].data(), kWidth * sizeof(float)) == 0;
        CHECK_MSG(same, "%s: the output is not the all-resident run's", c.name);
        if (plan.direct) {
            CHECK(counters.direct_writes >= (uint64_t) (kLayers - 2) * kPasses && counters.copies == 2);   // only the resident prefix was copied
            std::printf("%s: direct writes (%llu), bit-identical\n", c.name, (unsigned long long) counters.direct_writes);
        } else {
            std::printf("%s: no direct path on this device (%s); the copy path ran, bit-identical\n", c.name, plan.why_not_direct.c_str());
        }
    }

}

// the ceiling on this device: measured, and labelled when the device is a software stand-in
static void test_ceiling(Device& dev) {
    double bus = 0;
    const Outcome mo = measure_bus(dev, 4ull << 20, 8, bus);
    CHECK_MSG(mo.ok && bus > 0, "measure_bus: %s", mo.why.c_str());
    LayerRingPlan plan;
    LayerRingOptions opt;
    opt.slots = 2;
    opt.resident_layers = 2;
    opt.budget_bytes = 4 * kLayerBytes;
    CHECK(plan_layer_ring(std::vector<uint64_t>(kLayers, kLayerBytes), opt, dev.desc().caps.host_visible_device_bytes, plan).ok);
    const bool stand_in = dev.desc().kind == basalt::backend::DeviceKind::Cpu;
    const RingCeiling c = ring_ceiling(plan, bus, stand_in, true);
    const std::string line = ring_report(plan, c);
    std::printf("%s\n", line.c_str());
    CHECK(has(line, "bus ceiling") && has(line, "measured") && c.tokens_per_s > 0);
    CHECK(has(line, "CI stand-in") == stand_in);
}

int main() {
    Env e;
    open_or_skip(e);
    Device& dev = *e.dev;
    if (!op_present(dev, dev.ops().matvec != nullptr && dev.ops().silu != nullptr, "matvec and silu")) return 1;
    const Passes w = make_weights();

    // the all-resident run: the reference, and itself a ring with nothing to stream
    LayerRingPlan base_plan;
    const Passes ref = run(dev, {"all resident", 2, kLayers, true, RingDirect::Off}, w, &base_plan, nullptr);
    CHECK(ref.size() == (size_t) kPasses && base_plan.resident == kLayers && base_plan.slots == 0);
    for (const auto& v : ref) {
        double sum = 0;
        for (float f : v) sum += std::fabs(f);
        CHECK(sum > 0.01);   // not a stack that collapsed to zero
    }
    test_ring_shapes(dev, w, ref);
    test_direct_path(dev, w, ref);
    test_ceiling(dev);
    return finish("layer_ring_vulkan_test");
}
