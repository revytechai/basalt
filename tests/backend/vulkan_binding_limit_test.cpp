// tests/backend/vulkan_binding_limit_test.cpp - the storage-buffer limit of a shader's descriptor set (#2901). The device reads maxPerStageDescriptorStorageBuffers and
// maxDescriptorSetStorageBuffers into its caps; an op whose shader binds more buffers than the device allows is dropped from the op table at open (listed as missing,
// with the reason), and a dispatch of such a shader is refused with a named reason, never made. The Vulkan minimum is 4; some mobile and older drivers are low.
#include "vulkan_test_util.hpp"


#include <algorithm>

using namespace vkt;

namespace {

bool listed(const std::vector<std::string>& v, const char* name) { return std::find(v.begin(), v.end(), name) != v.end(); }

bool refusal_names(const VulkanDevice& dev, const char* op, const char* needs, const char* limit) {
    for (const std::string& r : dev.binding_refusals())
        if (has(r, op) && has(r, needs) && has(r, limit)) return true;
    return false;
}

/// What a device's own storage-buffer limit says: the attend shader binds 14 storage buffers, so it is in the table when the limit takes them and gone (with the reason naming the limit) when it
/// does not; and no other op is dropped for the storage limit itself (a refusal for the workgroup memory or the push constants is another limit's business, and does not fail this test).
static void check_own_limit(VulkanDevice& dev, uint32_t real) {
    const bool fits = real >= 14;
    if (fits) {
        CHECK_MSG(dev.ops().qsa_attend_splitk != nullptr, "limit %u: the attend shader was dropped though it fits", real);
        CHECK_MSG(!refusal_names(dev, "qsa_attend_splitk", "storage buffers", std::to_string(real).c_str()), "limit %u: the attend shader was refused for the storage limit", real);
    } else {
        CHECK_MSG(dev.ops().qsa_attend_splitk == nullptr, "limit %u: the attend shader is still in the op table", real);
        CHECK_MSG(refusal_names(dev, "qsa_attend_splitk", "storage buffers", std::to_string(real).c_str()), "limit %u: no reason names the attend shader, what it needs and the limit", real);
    }
    for (const std::string& r : dev.binding_refusals()) {
        if (!fits && has(r, "qsa_attend_splitk")) continue;   // the attend's own refusal, checked above
        CHECK_MSG(!has(r, "storage buffers"), "an op was dropped for the storage limit: %s", r.c_str());
    }
}

}  // namespace

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const VkPhysicalDeviceLimits& lim = dev.limits();
    const uint32_t real = std::min(lim.maxPerStageDescriptorStorageBuffers, lim.maxDescriptorSetStorageBuffers);
    // the caps carry the limit, read from the two Vulkan limits
    CHECK_MSG(dev.desc().caps.max_storage_buffers == real && real >= 4, "caps %u, the smaller of the device's two limits %u", dev.desc().caps.max_storage_buffers, real);
    CHECK(dev.storage_buffer_limit() == real);
    std::printf("storage buffers per shader: %u (per stage %u, per set %u)\n", real, lim.maxPerStageDescriptorStorageBuffers, lim.maxDescriptorSetStorageBuffers);
    // the device's own limit: the attend shader is there when the limit takes its 14 storage buffers, and gone with the reason when it does not
    check_own_limit(dev, real);
    if (real < 14) std::printf("this device allows fewer than 14: the attend is already dropped\n");

    const struct { uint32_t limit; const char* dropped[6]; const char* kept; } cases[] = {
        {13, {"qsa_attend_splitk", nullptr}, "kv_append"},
        {7, {"qsa_attend_splitk", "kv_append", "idx_key_append_pool", nullptr}, "gdn_step_norm"},
        {4, {"qsa_attend_splitk", "kv_append", "idx_key_append_pool", "gdn_step_norm", "attention", "moe_gate_up_banked"}, "matvec"},
    };
    for (const auto& c : cases) {
        dev.limit_storage_buffers(c.limit);
        CHECK(dev.storage_buffer_limit() == c.limit);
        const OpsSummary s = summarize_ops(dev.ops());
        for (const char* const* n = c.dropped; n < c.dropped + 6 && *n != nullptr; ++n) {
            CHECK_MSG(listed(s.missing, *n), "limit %u: %s is still in the op table", c.limit, *n);
            CHECK_MSG(refusal_names(dev, *n, "storage buffers", std::to_string(c.limit).c_str()), "limit %u: no reason names %s, what it needs and the limit", c.limit, *n);
        }
        CHECK_MSG(!listed(s.missing, c.kept), "limit %u: %s was dropped though it fits", c.limit, c.kept);
        std::printf("limit %u: %zu op(s) dropped, e.g. %s\n", c.limit, s.missing.size(), dev.binding_refusals().empty() ? "-" : dev.binding_refusals()[0].c_str());
    }
    // a dispatch of a shader that needs more than the limit is refused with the shader, the count and the limit
    {
        dev.limit_storage_buffers(8);
        const Outcome o = dispatch_over_limit(dev, ShaderId::QsaAttendF16, 14, 24);
        CHECK_MSG(!o.ok && has(o.why, "qsa_attend_splitk_f16") && has(o.why, "14") && has(o.why, "8"), "dispatch over the limit: %s", o.why.c_str());
        std::printf("a dispatch over the limit: %s\n", o.why.c_str());
    }
    // the device's own limit again: nothing dropped for it
    dev.limit_storage_buffers(0);
    CHECK(dev.storage_buffer_limit() == real);
    check_own_limit(dev, real);
    return finish("vulkan_binding_limit_test");
}
