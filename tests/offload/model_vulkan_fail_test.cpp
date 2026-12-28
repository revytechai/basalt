// tests/offload/model_vulkan_fail_test.cpp - the model's open() against a device that cannot hold every buffer it asks for: the allocation or the upload of a chosen index fails, and the open
// must refuse with the reason and leave no model open. The buffers the model made are given back: the device is left as it was.
#include "vulkan_test.hpp"

#include "failing_device.hpp"
#include "model_pack.hpp"
#include "nvfp4_blobs.hpp"

#include "basalt/models/qwen4a3b/vulkan_model.hpp"

#include <string>

using namespace vkt;
namespace cpu = basalt::kernels::cpu;
namespace off = basalt::offload;
namespace q4 = basalt::models::qwen4a3b;
using namespace tiny;

namespace {

// the options the model is opened with: every expert on the card, the tiny model's cache
q4::VulkanOptions options() {
    q4::VulkanOptions o;
    o.expert_card_slots = E;
    o.max_cells = 32;
    o.ring_slots = 2;
    return o;
}

// one open against a device that fails the `index`th allocation (or upload): the open must refuse, say why, and leave no model open
void one_failure(VulkanDevice& dev, const std::string& path, const q4::VulkanOptions& o, bool upload, int index) {
    const uint64_t before = dev.memory_buffer_bytes();
    fake::FailingDevice failing(dev);
    failing.alloc_index = upload ? 0 : index;
    failing.upload_index = upload ? index : 0;
    q4::VulkanModel model;
    std::string why;
    const bool opened = model.open(failing, modelpack::kProfile, path, o, why);
    const char* what = upload ? "upload" : "allocation";
    if ((upload ? failing.uploads : failing.allocs) < index) return;   // the open asked for less this time: the failure never happened
    CHECK_MSG(!opened, "the %s %d failed and the model opened anyway", what, index);
    CHECK_MSG(!model.is_open(), "the %s %d failed and the model is open", what, index);
    CHECK_MSG(has(why, upload ? "the copy was refused" : "the device has no room"), "the %s %d failed and the open does not say why: %s", what, index, why.c_str());
    CHECK_MSG(dev.memory_buffer_bytes() == before, "the %s %d failed: the device holds %llu bytes more than before (%s)", what, index, (unsigned long long) (dev.memory_buffer_bytes() - before), why.c_str());
    failing.allocs = failing.uploads = 0;   // the same failure without a reason: refused all the same, and the open has one of its own
    failing.mute = true;
    why = "a reason of before";   // must not pass for this attempt's
    const bool muted = model.open(failing, modelpack::kProfile, path, o, why);
    CHECK_MSG(!muted && !why.empty() && !has(why, "a reason of before"), "the %s %d failed without a reason: the open %s, and says '%s'", what, index, muted ? "went on" : "refused", why.c_str());
    failing.alloc_index = failing.upload_index = 0;   // the device works again: the same model opens, the failure before it is forgotten
    const bool again = model.open(failing, modelpack::kProfile, path, o, why);
    CHECK_MSG(again && why.empty(), "after the %s %d failed the same model does not open: %s", what, index, why.c_str());
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, f, err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", err.c_str());
        return 1;
    }
    Weights w = modelpack::weights_for(f, false);
    static synth::TempDir dir;
    const std::string path = modelpack::write_model(dir.path, w, f, modelpack::Faults{}, "model.basalt");
    const q4::VulkanOptions o = options();

    // the open that works, and what it asks the device for
    int allocs = 0, uploads = 0;
    {
        fake::FailingDevice counting(*e.dev);
        q4::VulkanModel model;
        std::string why;
        CHECK_MSG(model.open(counting, modelpack::kProfile, path, o, why), "the model opens: %s", why.c_str());
        allocs = counting.allocs;
        uploads = counting.uploads;
        CHECK_MSG(model.is_open(), "the model opened and is not open");
    }
    std::printf("the open asks the device for %d allocations and %d uploads\n", allocs, uploads);

    // every allocation that fails must stop the open
    for (int i = 1; i <= allocs; ++i) one_failure(*e.dev, path, o, false, i);
    // and every upload that fails
    for (int i = 1; i <= uploads; ++i) one_failure(*e.dev, path, o, true, i);
    std::printf(g_fail == 0 ? "model_vulkan_fail_test: ok\n" : "model_vulkan_fail_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
