// tests/backend/vulkan_sample_cost.cpp - not a test: what a sampled token costs on the host and on the device, at the real vocabulary (#2912).
// The program draws a sampled request on the host (model/op_session.cpp: the window's logits are read back and sample_reference picks); CUDA draws on the device. Per window this
// times, over N repeats at a vocabulary of 248320 (the Qwen4-35B-A3B pack's):
//   host   = download the row's logits + sample_reference on them
//   host-draw-only = sample_reference alone (the sort and the draw, no readback)
//   device = the device `sample` op + download of the one token
// for the narrow path (top_k 40, top_p, temperature) and the wide path (top_k 0: the whole row sorted). On lavapipe the "device" is the CPU, so its times say nothing about a GPU;
// run it on the card (a GB10: `vulkan_sample_cost 200`) for the figure that matters.
#include "vulkan_test.hpp"

#include "basalt/backend/sampler_reference.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>

using namespace vkt;

namespace {
constexpr int kVocab = 248320;
double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::max(3, std::atoi(argv[1])) : 50;
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s, vocabulary %d, %d repeats\n", dev.desc().name.c_str(), kVocab, reps);
    std::vector<float> logits = random_floats((size_t) kVocab, -8.0f, 8.0f, 77);
    bool ok = true, ok2 = true;
    Span sl = upload_floats(dev, logits, &ok), so = upload_ints(dev, std::vector<int32_t>(1, -1), &ok2);
    Span none = so;
    if (!(ok && ok2)) { std::printf("FAIL: upload\n"); return 1; }
    struct Case { const char* name; int top_k; };
    for (const Case& c : {Case{"narrow (top_k 40)", 40}, Case{"wide (top_k 0, whole row sorted)", 0}}) {
        basalt::backend::SamplerParams p;
        p.top_k = c.top_k;
        p.top_p = 0.95f;
        p.temperature = 0.7f;
        p.seed = 12345;
        std::vector<double> host, host_draw, device;
        std::vector<float> row(kVocab);
        int sink = 0;
        for (int i = 0; i < reps; ++i) {
            p.counter = (uint64_t) i;
            auto t = std::chrono::steady_clock::now();
            const Outcome d = dev.download(sl.buf, 0, row.data(), (size_t) kVocab * 4, dev.queue());
            const int tok = basalt::backend::sample_reference(row.data(), kVocab, nullptr, 0, p, 0);
            host.push_back(ms_since(t));
            sink += tok + (d.ok ? 0 : 1);
            t = std::chrono::steady_clock::now();
            sink += basalt::backend::sample_reference(row.data(), kVocab, nullptr, 0, p, 0);
            host_draw.push_back(ms_since(t));
            if (dev.ops().sample != nullptr) {
                t = std::chrono::steady_clock::now();
                const Outcome o = dev.ops().sample(dev, dev.queue(), {.logits = sl, .history = none, .out = so, .rows = 1, .n_vocab = kVocab, .n_history = 0, .params = p});
                const std::vector<int32_t> got = download_ints(dev, so);
                device.push_back(ms_since(t));
                if (!o.ok) { std::printf("sample: %s\n", o.why.c_str()); break; }
                sink += got[0] == tok ? 0 : 1;   // the same token, which vulkan_sampler_test holds
            }
        }
        std::printf("%-34s host %.3f ms (draw alone %.3f)", c.name, median(host), median(host_draw));
        if (!device.empty()) std::printf(", device %.3f ms", median(device));
        else std::printf(", device: no sample op on this device");
        std::printf("   [%d]\n", sink & 1);
    }
    return 0;
}
