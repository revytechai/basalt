// tests/backend/vulkan_pipeline_stats_test.cpp - the driver's statistics of each pipeline (VulkanBackend::set_pipeline_statistics, vk_pipeline_stats.cpp), against a STAND-IN for the driver's
// answer: lavapipe has no VK_KHR_pipeline_executable_properties, so the entry points the device goes through are wrapped here. The wrappers list the extension (or hide it), take it and its feature
// out of what reaches the real driver, note what the device asked for, and answer with the names an NVIDIA driver uses. The real driver compiles and runs every shader.
//   off       nothing is asked of the driver, no flag is set on a pipeline, no line is made
//   on        one line a pipeline at the moment it is made and none for a dispatch that finds it made; the kernel, its constants, the driver's names and values; the same dispatches and the same bits
//   refused   without the extension, without its feature or without its entry points: one line that says which, and the ops run
//   error     a driver that fails to answer: the line says so and the op's outcome is the op's own
#include "vulkan_test_util.hpp"

using namespace vkt;

namespace {

enum class Driver { Answers, NoExtension, NoFeature, NoEntryPoints, Fails };

/// What the device asked of the stand-in, and what the stand-in is told to be.
struct StandIn {
    Driver driver = Driver::Answers;
    VkApi real;                                        ///< the runtime's own entry points
    PFN_vkCreateComputePipelines create_pipelines = nullptr;
    bool extension_asked = false, feature_on = false;
    int fetched = 0, flagged = 0, made = 0, answered = 0;
} g;

constexpr uint64_t kNoLocal = 0x1000000000ull;         // what the NVIDIA driver says for no local memory

VKAPI_ATTR VkResult VKAPI_CALL list_extensions(VkPhysicalDevice pd, const char* layer, uint32_t* n, VkExtensionProperties* out) {
    uint32_t have = 0;
    VkResult r = g.real.EnumerateDeviceExtensionProperties(pd, layer, &have, nullptr);
    std::vector<VkExtensionProperties> all(have);
    if (r == VK_SUCCESS && have > 0) r = g.real.EnumerateDeviceExtensionProperties(pd, layer, &have, all.data());
    if (r != VK_SUCCESS) return r;
    std::erase_if(all, [](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0; });
    if (g.driver != Driver::NoExtension) {
        VkExtensionProperties e{};
        std::snprintf(e.extensionName, sizeof e.extensionName, "%s", VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        all.push_back(e);
    }
    if (out != nullptr) std::copy(all.begin(), all.begin() + std::min<size_t>(*n, all.size()), out);
    *n = (uint32_t) all.size();
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL features(VkPhysicalDevice pd, VkPhysicalDeviceFeatures2* f) {
    auto* first = static_cast<VkBaseOutStructure*>(f->pNext);
    if (first == nullptr || first->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR) return g.real.GetPhysicalDeviceFeatures2(pd, f);
    reinterpret_cast<VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR*>(first)->pipelineExecutableInfo = g.driver == Driver::NoFeature ? VK_FALSE : VK_TRUE;
}

VKAPI_ATTR VkResult VKAPI_CALL properties(VkDevice, const VkPipelineInfoKHR*, uint32_t* n, VkPipelineExecutablePropertiesKHR* out) {
    if (out != nullptr) {
        out->stages = VK_SHADER_STAGE_COMPUTE_BIT;
        std::snprintf(out->name, sizeof out->name, "CS");
        out->subgroupSize = 32;
    }
    *n = 1;
    return VK_SUCCESS;
}

// the first pipeline answered has no local memory, the second 160 bytes of it; the last two statistics are no driver's: they show the other formats and a quote in a name
VKAPI_ATTR VkResult VKAPI_CALL statistics(VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t* n, VkPipelineExecutableStatisticKHR* out) {
    if (g.driver == Driver::Fails) return VK_ERROR_OUT_OF_HOST_MEMORY;
    struct Row { const char* name; uint64_t value; };
    const Row rows[] = {{"Register Count", 51}, {"Binary Size", 11136}, {"Stack Size", 0}, {"Local Memory Size", kNoLocal + (g.answered == 1 ? 160 : 0)}, {"Shared Memory Size", 4096}};
    constexpr uint32_t kRows = 5;
    if (out == nullptr) { *n = kRows + 2; return VK_SUCCESS; }
    for (uint32_t i = 0; i < kRows; ++i) {
        std::snprintf(out[i].name, sizeof out[i].name, "%s", rows[i].name);
        out[i].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
        out[i].value.u64 = rows[i].value;
    }
    std::snprintf(out[kRows].name, sizeof out[kRows].name, "A \"flag\"");
    out[kRows].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR;
    out[kRows].value.b32 = VK_TRUE;
    std::snprintf(out[kRows + 1].name, sizeof out[kRows + 1].name, "Ratio");
    out[kRows + 1].format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR;
    out[kRows + 1].value.f64 = 0.5;
    ++g.answered;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL create_pipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* a, VkPipeline* out) {
    std::vector<VkComputePipelineCreateInfo> own(infos, infos + n);
    for (VkComputePipelineCreateInfo& i : own) {
        if (i.flags & VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR) ++g.flagged;
        i.flags &= ~(VkPipelineCreateFlags) VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        ++g.made;
    }
    return g.create_pipelines(d, c, n, own.data(), a, out);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_function(VkDevice d, const char* name) {
    const bool props = std::strcmp(name, "vkGetPipelineExecutablePropertiesKHR") == 0;
    if (props || std::strcmp(name, "vkGetPipelineExecutableStatisticsKHR") == 0) {
        ++g.fetched;
        if (g.driver == Driver::NoEntryPoints) return nullptr;
        return props ? reinterpret_cast<PFN_vkVoidFunction>(properties) : reinterpret_cast<PFN_vkVoidFunction>(statistics);
    }
    const PFN_vkVoidFunction f = g.real.GetDeviceProcAddr(d, name);
    if (std::strcmp(name, "vkCreateComputePipelines") != 0) return f;
    g.create_pipelines = reinterpret_cast<PFN_vkCreateComputePipelines>(f);
    return reinterpret_cast<PFN_vkVoidFunction>(create_pipelines);
}

VKAPI_ATTR VkResult VKAPI_CALL create_device(VkPhysicalDevice pd, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* a, VkDevice* out) {
    VkDeviceCreateInfo ci = *info;
    std::vector<const char*> names;
    for (uint32_t i = 0; i < ci.enabledExtensionCount; ++i) {
        if (std::strcmp(ci.ppEnabledExtensionNames[i], VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) g.extension_asked = true;
        else names.push_back(ci.ppEnabledExtensionNames[i]);
    }
    ci.enabledExtensionCount = (uint32_t) names.size();
    ci.ppEnabledExtensionNames = names.data();
    const auto* first = static_cast<const VkBaseInStructure*>(ci.pNext);
    if (first != nullptr && first->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR) {
        g.feature_on = reinterpret_cast<const VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR*>(first)->pipelineExecutableInfo == VK_TRUE;
        ci.pNext = first->pNext;
    }
    return g.real.CreateDevice(pd, &ci, a, out);
}

/// What one run of the short sequence left behind.
struct Result {
    std::vector<std::string> lines;
    std::vector<float> bits;
    uint64_t dispatches = 0, pipelines = 0;
};

// scale twice (one pipeline), then the same reduction by its constant and by the module without subgroup operations (two)
Result run(const std::shared_ptr<Runtime>& rt, Driver driver, bool asked) {
    const VkApi real = g.real;
    g = StandIn{};
    g.real = real;
    g.driver = driver;
    Result res;
    std::unique_ptr<VulkanDevice> dev;
    Outcome o = VulkanDevice::create(rt, 0, kTestCacheDirectory, dev, false, asked);
    CHECK_MSG(o.ok, "create: %s", o.why.c_str());
    if (!o.ok) return res;
    dev->set_sync_timeout_ns(kTestSyncTimeoutNs);
    const OpTable& t = dev->ops();
    Span x = upload_floats(*dev, random_floats(256, -1.0f, 1.0f, 5)), w = upload_floats(*dev, random_floats(64, 0.5f, 1.5f, 6)), out = scratch_floats(*dev, 256);
    const size_t at_open = dev->pipeline_statistics().size();
    CHECK(t.scale(*dev, dev->queue(), x, 0.5f).ok);
    CHECK_MSG(!asked || driver != Driver::Answers || dev->pipeline_statistics().size() == at_open + 1, "the line comes when the pipeline is made, before any wait");
    CHECK(t.scale(*dev, dev->queue(), x, 0.5f).ok);
    for (const ReduceMode m : {ReduceMode::Shared, ReduceMode::SharedModule}) {
        dev->set_reduce_mode(m);
        CHECK(t.rms_norm_rows(*dev, dev->queue(), x, w, 4, 64, 1e-6f, out).ok);
    }
    res.bits = download_floats(*dev, out);
    res.lines = dev->pipeline_statistics();
    res.dispatches = dev->dispatch_commands();
    res.pipelines = dev->pipelines_created();
    for (Span* s : {&x, &w, &out}) dev->free(s->buf);
    return res;
}

void check_refused(const std::shared_ptr<Runtime>& rt, Driver driver, const char* why, const Result& off) {
    const Result r = run(rt, driver, true);
    CHECK_MSG(r.lines.size() == 1 && has(r.lines[0], "pipeline statistics: not available: ") && has(r.lines[0], why), "%zu lines, the first: %s", r.lines.size(), r.lines.empty() ? "" : r.lines[0].c_str());
    CHECK(g.flagged == 0 && r.bits == off.bits && r.dispatches == off.dispatches);
    CHECK(g.extension_asked == (driver == Driver::NoEntryPoints));
}

}  // namespace

// nothing is asked of the driver: no line, no flag, no entry point
static Result the_statistics_off(const std::shared_ptr<Runtime>& rt) {
    const Result off = run(rt, Driver::Answers, false);
    CHECK(off.lines.empty() && off.pipelines == 3 && g.made == 3 && off.dispatches == 4);
    CHECK_MSG(!g.extension_asked && !g.feature_on && g.fetched == 0 && g.flagged == 0 && g.answered == 0, "off: extension %d, feature %d, entry points %d, flags %d, answers %d", g.extension_asked,
              g.feature_on, g.fetched, g.flagged, g.answered);
    return off;
}

// one line a pipeline at the moment it is made, and none for a dispatch that finds it made
static void the_statistics_on(const std::shared_ptr<Runtime>& rt, const Result& off) {
    const Result on = run(rt, Driver::Answers, true);
    CHECK(g.extension_asked && g.feature_on && g.fetched == 2 && g.flagged == 3 && g.answered == 3);
    CHECK(on.dispatches == off.dispatches && on.pipelines == off.pipelines && on.bits == off.bits);
    const std::string head = " executable=\"CS\" subgroup=32 \"Register Count\"=51 \"Binary Size\"=11136 \"Stack Size\"=0 \"Local Memory Size\"=", tail = " \"Shared Memory Size\"=4096 \"A 'flag'\"=true \"Ratio\"=0.5";
    const std::string want[] = {"pipeline statistics: kernel=scale spec=none" + head + "68719476736" + tail, "pipeline statistics: kernel=rms_norm_rows spec=0:1" + head + "68719476896" + tail,
                                "pipeline statistics: kernel=rms_norm_rows module=rms_norm_rows_shared spec=0:0" + head + "68719476736" + tail};
    CHECK(on.lines.size() == 3);
    for (size_t i = 0; i < on.lines.size() && i < 3; ++i) CHECK_MSG(on.lines[i] == want[i], "\n  got  %s\n  want %s", on.lines[i].c_str(), want[i].c_str());
}

// a driver that fails to answer: the line says so and the op's outcome is the op's own
static void a_driver_that_fails(const std::shared_ptr<Runtime>& rt, const Result& off) {
    const Result fails = run(rt, Driver::Fails, true);
    CHECK(fails.lines.size() == 3 && fails.bits == off.bits);
    for (const std::string& l : fails.lines) CHECK_MSG(has(l, "kernel=") && has(l, "error=\"vkGetPipelineExecutableStatisticsKHR: VK_ERROR_OUT_OF_HOST_MEMORY\""), "%s", l.c_str());
}

int main() {
    Env e;
    open_or_skip(e);
    if (const OpTable& t = e.dev->ops(); !t.scale || !t.rms_norm_rows) {   // a build whose table lacks them cannot run this test, and says so: never a call through a null field, and no skip
        std::string missing;
        for (const char* name : ops_missing(t)) missing += std::string(" ") + name;
        std::printf("FAIL: this test needs the ops scale and rms_norm_rows; the device's table has no%s\n", missing.c_str());
        return 1;
    }
    e.dev.reset();
    std::shared_ptr<Runtime> rt;
    Outcome o = Runtime::create(rt);
    CHECK_MSG(o.ok, "runtime: %s", o.why.c_str());
    if (!o.ok) return finish("vulkan_pipeline_stats_test");
    g.real = rt->api;
    rt->api.EnumerateDeviceExtensionProperties = list_extensions;
    rt->api.GetPhysicalDeviceFeatures2 = features;
    rt->api.CreateDevice = create_device;
    rt->api.GetDeviceProcAddr = device_function;

    const Result off = the_statistics_off(rt);
    the_statistics_on(rt, off);
    check_refused(rt, Driver::NoExtension, "the device has no VK_KHR_pipeline_executable_properties", off);
    check_refused(rt, Driver::NoFeature, "without its feature pipelineExecutableInfo", off);
    check_refused(rt, Driver::NoEntryPoints, "without its entry points", off);
    a_driver_that_fails(rt, off);
    return finish("vulkan_pipeline_stats_test");
}
