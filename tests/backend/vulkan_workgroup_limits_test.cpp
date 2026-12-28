// tests/backend/vulkan_workgroup_limits_test.cpp - what every shader asks of a device besides buffers (#2909, the AMD and Intel readiness audit): the workgroup shared memory it
// declares (Vulkan guarantees maxComputeSharedMemorySize of 16384 bytes) and its push-constant block (maxPushConstantsSize of 128 bytes), read from the SPIR-V words.
//   * every embedded module reads: the push block of the table is the module's, no block is above 128 bytes, no module declares more shared memory than the ratchet below, and a
//     workgroup is no larger than the shaders' 256;
//   * a device whose limits are the specification's minimum (set the way limit_storage_buffers sets its own): the ops whose shaders do not fit are dropped from the op table at
//     open with the shader's bytes and the limit in the reason, and a dispatch of such a shader is refused by name, never handed to the driver;
//   * the limits that hold everything: nothing dropped, the dispatch goes through;
//   * the subgroup: only the reducing shaders' subgroup modules use a subgroup operation or built-in, and the module made without them uses none.
#include "variant_audit.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>

using namespace vkt;

namespace {

constexpr uint32_t kSpecSharedMinimum = 16384, kSpecPushMinimum = 128;
// the most workgroup memory any shader declares today (qsa_attend_splitk): a shader that grows past it is a decision, made here and in docs, not a drift
constexpr uint64_t kSharedRatchet = 24832;

bool listed(const std::vector<std::string>& v, const char* name) { return std::find(v.begin(), v.end(), name) != v.end(); }

bool refusal_names(const VulkanDevice& dev, const char* op, const char* what, const std::string& limit) {
    for (const std::string& r : dev.binding_refusals())
        if (has(r, op) && has(r, what) && has(r, limit.c_str())) return true;
    return false;
}

}  // namespace

// every embedded module reads: the push block of the table is the module's, no block is above 128 bytes, no module declares more shared memory than the ratchet below, and a
// workgroup is no larger than the shaders' 256
static void every_module_reads(VulkanDevice& dev, uint64_t& widest, uint32_t& biggest_push) {
    // The opt-in kernel variants (VulkanDevice::opt_in_shader) may be above the bounds of the shaders a device always runs, because select_kernels takes one only where the device's limits fit it. That is
    // TESTED, not assumed: every shader select_kernels can put in a plan (asked of the device) must be an opt-in one, and vulkan_variant_limits_test checks that at the specification's minimum none is taken.
    const std::set<int> reachable = reachable_variants(dev);
    for (const int id : reachable) CHECK_MSG(VulkanDevice::opt_in_shader((ShaderId) id), "%s can be chosen by select_kernels but is not an opt-in variant: it would run unchecked", shader_blob((ShaderId) id, false).name);
    widest = 0;
    biggest_push = 0;
    const char* widest_name = "";
    for (int i = 0; i < (int) ShaderId::Count; ++i) {
        for (const bool shared_only : {false, true}) {
            const ShaderBlob& b = shader_blob((ShaderId) i, shared_only);
            if (shared_only && !shader_blob((ShaderId) i, false).reduces) continue;
            const SpirvUse u = spirv_use(b.words, b.word_count);
            CHECK_MSG(u.valid, "%s: the module does not read", b.name);
            CHECK_MSG(u.push_bytes == b.push_bytes, "%s: the table says %u push bytes, the module declares %u", b.name, b.push_bytes, u.push_bytes);
            CHECK_MSG(u.push_bytes <= kSpecPushMinimum, "%s: %u push bytes, above the %u every device has", b.name, u.push_bytes, kSpecPushMinimum);
            const bool variant = VulkanDevice::opt_in_shader((ShaderId) i);
            CHECK_MSG(variant || u.shared_bytes <= kSharedRatchet, "%s: %llu bytes of workgroup memory, above the ratchet %llu", b.name, (unsigned long long) u.shared_bytes, (unsigned long long) kSharedRatchet);
            const uint64_t invocations = (uint64_t) std::max(u.local_size[0], 1u) * std::max(u.local_size[1], 1u) * std::max(u.local_size[2], 1u);
            CHECK_MSG(variant || invocations <= kWorkgroupSize, "%s: a workgroup of %llu invocations, the shaders' bound is %u", b.name, (unsigned long long) invocations, kWorkgroupSize);
            // the subgroup: only the module of a reducing shader that has subgroup operations in it uses them
            const bool may_use = !shared_only && b.reduces;
            CHECK_MSG(may_use || variant || !u.subgroup_ops, "%s uses a subgroup operation or built-in, and is not a reducing shader's subgroup module", b.name);
            if (may_use) CHECK_MSG(u.subgroup_ops, "%s reduces, but its subgroup module has no subgroup operation", b.name);
            if (!variant && u.shared_bytes > widest) { widest = u.shared_bytes; widest_name = b.name; }
            biggest_push = std::max(biggest_push, u.push_bytes);
        }
    }
    std::printf("the most workgroup memory a shader declares: %llu bytes (%s); the largest push block: %u bytes\n", (unsigned long long) widest, widest_name, biggest_push);
    CHECK(widest > kSpecSharedMinimum);   // the audit's finding: two shaders do not fit a device at the specification's minimum
}

// a device at the specification's minimum for workgroup memory
static void a_device_at_the_minimum_for_workgroup_memory(VulkanDevice& dev) {
    dev.limit_shared_memory(kSpecSharedMinimum);
    CHECK(dev.shared_memory_limit() == kSpecSharedMinimum);
    {
        const OpsSummary s = summarize_ops(dev.ops());
        for (const char* op : {"sample", "qsa_attend_splitk"}) {
            CHECK_MSG(listed(s.missing, op), "workgroup memory %u: %s is still in the op table", kSpecSharedMinimum, op);
            CHECK_MSG(refusal_names(dev, op, "workgroup shared memory", std::to_string(kSpecSharedMinimum)), "no reason names %s, its bytes and the limit", op);
        }
        CHECK(!listed(s.missing, "matvec") && !listed(s.missing, "attention"));
        for (const std::string& r : dev.binding_refusals()) std::printf("  %s\n", r.c_str());
    }
}

// a dispatch of such a shader is refused with the shader, its bytes and the limit
static void a_dispatch_over_the_limit(VulkanDevice& dev) {
    const Outcome o = dispatch_over_limit(dev, ShaderId::Sample, 4, 30);
    CHECK_MSG(!o.ok && has(o.why, "sample") && has(o.why, "19328") && has(o.why, "16384"), "dispatch over the workgroup memory: %s", o.why.c_str());
    std::printf("a dispatch over the limit: %s\n", o.why.c_str());
}

// 32 KiB, which RDNA and Arc offer many times over, holds every shader
static void the_shaders_that_fit(VulkanDevice& dev) {
    dev.limit_shared_memory(32768);
    CHECK(dev.binding_refusals().empty() && dev.ops().sample != nullptr && dev.ops().qsa_attend_splitk != nullptr);
}

// a device with fewer push bytes than the biggest block (the sampler's, 120 of the 128)
static void a_device_with_fewer_push_bytes(VulkanDevice& dev, uint32_t biggest_push) {
    dev.limit_shared_memory(0);
    dev.limit_push_constants(biggest_push - 4);
    {
        const OpsSummary s = summarize_ops(dev.ops());
        CHECK_MSG(listed(s.missing, "sample") && refusal_names(dev, "sample", "push constants", std::to_string(biggest_push - 4)), "sample is not dropped for its push block");
        const Outcome o = dispatch_over_limit(dev, ShaderId::Sample, 4, 30);
        CHECK_MSG(!o.ok && has(o.why, "sample") && has(o.why, "push constants") && has(o.why, std::to_string(biggest_push - 4).c_str()), "dispatch over the push block: %s", o.why.c_str());
    }
    dev.limit_push_constants(kSpecPushMinimum);
    CHECK(dev.binding_refusals().empty());   // the specification's 128 holds every block
}

// the device's own limits again
static void the_devices_own_limits_again(VulkanDevice& dev, uint32_t real_shared, uint32_t real_push, uint64_t widest) {
    dev.limit_push_constants(0);
    CHECK(dev.shared_memory_limit() == real_shared && dev.push_constant_limit() == real_push);
    CHECK(real_shared < widest || dev.binding_refusals().empty());
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    uint64_t widest = 0;
    uint32_t biggest_push = 0;
    every_module_reads(dev, widest, biggest_push);

    const uint32_t real_shared = dev.shared_memory_limit(), real_push = dev.push_constant_limit();
    std::printf("this device: %u bytes of workgroup memory, %u bytes of push constants\n", real_shared, real_push);

    a_device_at_the_minimum_for_workgroup_memory(dev);
    a_dispatch_over_the_limit(dev);
    the_shaders_that_fit(dev);
    a_device_with_fewer_push_bytes(dev, biggest_push);
    the_devices_own_limits_again(dev, real_shared, real_push, widest);
    return finish("vulkan_workgroup_limits_test");
}
