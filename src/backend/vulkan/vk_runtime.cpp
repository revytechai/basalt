// src/backend/vulkan/vk_runtime.cpp - the loader library, the instance, and the device listing with its capabilities.
#include "vk_runtime.hpp"

#include "vk_common.hpp"

#include "basalt/log.hpp"

#include "basalt/backend/pairing.hpp"
#include "basalt/backend/policy.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

namespace basalt::backend::vulkan_detail {

bool has_extension(const VkApi& api, VkPhysicalDevice pd, const char* name) {
    uint32_t n = 0;
    if (api.EnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr) != VK_SUCCESS || n == 0) return false;
    std::vector<VkExtensionProperties> props(n);
    if (api.EnumerateDeviceExtensionProperties(pd, nullptr, &n, props.data()) < 0) return false;
    for (uint32_t i = 0; i < n; ++i)
        if (std::strcmp(props[i].extensionName, name) == 0) return true;
    return false;
}

namespace {

constexpr const char* kLoaderLibraryName = "vulkan";
constexpr int kLoaderLibraryMajor = 1;
constexpr uint32_t kProductVersion = 1;
constexpr const char* kExtPciBusInfo = "VK_EXT_pci_bus_info";
constexpr uint32_t kMemoryHeapDeviceLocal = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

std::string vk_text(const char* call, VkResult r, const char* hint = nullptr) {
    std::string s = std::string(call) + ": " + result_name(r);
    if (hint != nullptr) s += std::string(" (") + hint + ")";
    return s;
}

/// A memory type that is device local, host visible and host coherent, in a device-local heap: the device reads host
/// memory at full speed (an integrated GPU, a CPU implementation).
bool memory_is_unified(const VkPhysicalDeviceMemoryProperties& m) {
    constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < m.memoryTypeCount; ++i) {
        if ((m.memoryTypes[i].propertyFlags & want) != want) continue;
        if (m.memoryHeaps[m.memoryTypes[i].heapIndex].flags & kMemoryHeapDeviceLocal) return true;
    }
    return false;
}

/// The largest device-local heap that has a host-visible memory type: all of it where the device shares memory with the host, a
/// resizable BAR's window, or the small mappable heap of a card without one. 0 when no device-local type can be mapped.
uint64_t host_visible_device_bytes(const VkPhysicalDeviceMemoryProperties& m) {
    uint64_t best = 0;
    for (uint32_t i = 0; i < m.memoryTypeCount; ++i) {
        constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        if ((m.memoryTypes[i].propertyFlags & want) != want) continue;
        best = std::max<uint64_t>(best, m.memoryHeaps[m.memoryTypes[i].heapIndex].size);
    }
    return best;
}

}  // namespace

MemoryBudget device_local_budget(const VkApi& api, VkPhysicalDevice pd) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp{};
    mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mp.pNext = &budget;
    api.GetPhysicalDeviceMemoryProperties2(pd, &mp);
    MemoryBudget sum;
    for (uint32_t i = 0; i < mp.memoryProperties.memoryHeapCount; ++i) {
        if (!(mp.memoryProperties.memoryHeaps[i].flags & kMemoryHeapDeviceLocal)) continue;
        sum.budget += budget.heapBudget[i];
        sum.usage += budget.heapUsage[i];
        if (budget.heapBudget[i] > budget.heapUsage[i]) sum.free += budget.heapBudget[i] - budget.heapUsage[i];
    }
    return sum;
}

const char* result_name(VkResult r) {
    switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_INCOMPLETE: return "VK_INCOMPLETE";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
    case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
    default: return "an unnamed VkResult";
    }
}

namespace {
// The first instance this process makes is kept until the process ends. When the last VkInstance goes the loader unloads the driver's library, and the NVIDIA driver of the GB10 can be loaded a
// limited number of times in one process: 16 opens worked, the 17th failed (the loader then left the driver out and device 0 became lavapipe; with only that driver's ICD the 17th gave
// VK_ERROR_INCOMPATIBLE_DRIVER); opens that overlapped, so that an instance was always alive, went on for 100 of 100. Why the load fails is a guess (a slot of the driver's thread-local storage that
// is not given back at unload). One kept instance keeps the driver loaded. It is taken the moment the instance exists, so a first open that fails later (no device, a failed probe) keeps it too.
// It costs one instance and the loader library; a process that never makes an instance (one that only uses another backend) never makes it.
std::mutex g_keep_mutex;
std::shared_ptr<Runtime>* g_kept = nullptr;   // never destroyed: the process ends with it

void keep_driver_loaded(const std::shared_ptr<Runtime>& rt) {
    std::lock_guard<std::mutex> lock(g_keep_mutex);
    if (g_kept == nullptr) g_kept = new std::shared_ptr<Runtime>(rt);
}
}  // namespace

Outcome Runtime::create(std::shared_ptr<Runtime>& out) {
    std::shared_ptr<Runtime> rt(new Runtime());
    const std::string file = platform::DynLib::versioned_name(kLoaderLibraryName, kLoaderLibraryMajor);
    rt->lib_ = platform::DynLib::open_app(file);
    if (!rt->lib_) return {false, "load " + file + ": " + platform::DynLib::open_error()};
    rt->api.GetInstanceProcAddr = rt->lib_.sym<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
    if (rt->api.GetInstanceProcAddr == nullptr) return {false, "load " + file + ": no vkGetInstanceProcAddr in it"};
#define X(name)                                                                                                       \
    rt->api.name = reinterpret_cast<PFN_vk##name>(rt->api.GetInstanceProcAddr(VK_NULL_HANDLE, "vk" #name));          \
    if (rt->api.name == nullptr && std::strcmp(#name, "EnumerateInstanceVersion") != 0)                              \
        return {false, std::string("vkGetInstanceProcAddr: the loader has no vk") + #name};
    BASALT_VK_GLOBAL_FUNCTIONS(X)
#undef X
    // a 1.0 loader has no vkEnumerateInstanceVersion: the instance is then a 1.0 one, which this backend refuses
    uint32_t have = VK_API_VERSION_1_0;
    if (rt->api.EnumerateInstanceVersion != nullptr) rt->api.EnumerateInstanceVersion(&have);
    if (have < kApiVersionLeast) return {false, "vulkan loader reports an instance version below 1.1"};
    rt->api_version = std::min(have, kApiVersionWanted);

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = kProductName;
    app.applicationVersion = kProductVersion;
    app.pEngineName = kProductName;
    app.engineVersion = kProductVersion;
    app.apiVersion = rt->api_version;
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    const VkResult r = rt->api.CreateInstance(&ci, nullptr, &rt->instance);
    if (r != VK_SUCCESS)
        return {false, vk_text("vkCreateInstance", r, r == VK_ERROR_INCOMPATIBLE_DRIVER ? "no driver found, or none could start; VK_LOADER_DEBUG=error shows why" : nullptr)};
    keep_driver_loaded(rt);
#define X(name)                                                                                                      \
    rt->api.name = reinterpret_cast<PFN_vk##name>(rt->api.GetInstanceProcAddr(rt->instance, "vk" #name));            \
    if (rt->api.name == nullptr) return {false, std::string("vkGetInstanceProcAddr: the instance has no vk") + #name};
    BASALT_VK_INSTANCE_FUNCTIONS(X)
#undef X
#define X(name) rt->api.name = reinterpret_cast<PFN_vk##name>(rt->api.GetInstanceProcAddr(rt->instance, "vk" #name));
    BASALT_VK_INSTANCE_OPTIONAL_FUNCTIONS(X)
#undef X
    Outcome o = rt->list_devices();
    if (!o.ok) return o;
    out = std::move(rt);
    return {};
}

bool Runtime::driver_kept() {
    std::lock_guard<std::mutex> lock(g_keep_mutex);
    return g_kept != nullptr;
}

Runtime::~Runtime() {
    if (instance != VK_NULL_HANDLE && api.DestroyInstance != nullptr) api.DestroyInstance(instance, nullptr);
}

namespace {

// what is read of one physical device, a section at a time. The property and feature structures are chained to each other by pointer, so the probe stays where it is made.
class DeviceProbe {
public:
    DeviceProbe(const Runtime& runtime, VkPhysicalDevice handle) : rt_(runtime), api(runtime.api), h(handle) { pd.handle = handle; }
    bool find_compute_family();
    void read_properties();
    void read_features();
    void read_matrix_support();
    void describe(int index);
    void read_capabilities();
    void read_memory();
    PhysicalDevice pd;

private:
    const Runtime& rt_;
    const VkApi& api;
    VkPhysicalDevice h;
    bool dot_ext = false, v12 = false, v13 = false, has_pci = false;
    VkPhysicalDeviceProperties base{};
    VkPhysicalDeviceSubgroupProperties sub{};
    VkPhysicalDeviceMaintenance3Properties m3{};
    VkPhysicalDeviceDriverProperties drv{};
    VkPhysicalDeviceMaintenance4Properties m4{};
    VkPhysicalDeviceVulkan13Properties p13{};
    VkPhysicalDeviceIDProperties idp{};
    VkPhysicalDevicePCIBusInfoPropertiesEXT pcip{};
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostp{};
    VkPhysicalDevice16BitStorageFeatures st16{};
    VkPhysicalDeviceVulkan12Features f12{};
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{};
};

bool DeviceProbe::find_compute_family() {
    // a compute queue family: without one the device cannot run a shader and is not listed
    uint32_t nq = 0;
    api.GetPhysicalDeviceQueueFamilyProperties(h, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> fam(nq);
    api.GetPhysicalDeviceQueueFamilyProperties(h, &nq, fam.data());
    bool found = false;
    for (uint32_t i = 0; i < nq && !found; ++i)
        if (fam[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { pd.queue_family = i; found = true; }
    if (!found) return false;
    for (const VkQueueFamilyProperties& f : fam) pd.families.push_back({f.queueFlags, f.queueCount, f.timestampValidBits});
    pd.queues = plan_queues(pd.families, pd.queue_family);
    pd.host_import = has_extension(api, h, kExtHostImport);
    pd.memory_budget = has_extension(api, h, kExtMemoryBudget);
    pd.global_priority = has_extension(api, h, kExtGlobalPriority);
    dot_ext = has_extension(api, h, kExtIntegerDot);
    return true;
}

void DeviceProbe::read_properties() {
    // properties: the base, the subgroup block (core in 1.1), the allocation limit (1.1), the driver (1.2), buffers (1.3)
    sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    m3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
    // the subgroup size range (a device whose subgroups vary in width between pipelines must not run a shader that assumes 32)
    p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sub;
    sub.pNext = &m3;
    // the chain only holds structures the instance's version and the device's own version define
    api.GetPhysicalDeviceProperties2(h, &p2);
    base = p2.properties;
    pd.api_version = std::min(base.apiVersion, rt_.api_version);
    v12 = pd.api_version >= VK_API_VERSION_1_2;
    v13 = pd.api_version >= VK_API_VERSION_1_3;
    idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    pcip.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
    has_pci = has_extension(api, h, kExtPciBusInfo);
    hostp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    {   // the second call: the identity (core 1.1), and whatever the device's version and extensions add
        VkBaseOutStructure* tail = reinterpret_cast<VkBaseOutStructure*>(&m3);
        tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&idp);
        tail = reinterpret_cast<VkBaseOutStructure*>(&idp);
        if (v12) { tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&drv); tail = reinterpret_cast<VkBaseOutStructure*>(&drv); }
        if (v13) {
            tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&m4);
            tail = reinterpret_cast<VkBaseOutStructure*>(&m4);
            tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&p13);
            tail = reinterpret_cast<VkBaseOutStructure*>(&p13);
        }
        if (pd.host_import) { tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&hostp); tail = reinterpret_cast<VkBaseOutStructure*>(&hostp); }
        if (has_pci) tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&pcip);
        api.GetPhysicalDeviceProperties2(h, &p2);
    }
    if (pd.host_import) pd.host_import_alignment = hostp.minImportedHostPointerAlignment;
    pd.limits = base.limits;
    std::memcpy(pd.cache_uuid, base.pipelineCacheUUID, VK_UUID_SIZE);
    pd.device_id = base.deviceID;
    pd.driver_version = base.driverVersion;
    api.GetPhysicalDeviceMemoryProperties(h, &pd.memory);
    pd.max_allocation_bytes = m3.maxMemoryAllocationSize != 0 ? m3.maxMemoryAllocationSize : (uint64_t) 1 << 30;
    pd.max_buffer_bytes = v13 && m4.maxBufferSize != 0 ? m4.maxBufferSize : pd.max_allocation_bytes;
    constexpr VkSubgroupFeatureFlags arith = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    pd.subgroup_arithmetic = (sub.supportedOperations & arith) == arith && (sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT);
    // the shuffle-tree kernels assume a subgroup of exactly 32 lanes in a compute shader: the device must have the relative shuffle, report 32, and (Vulkan 1.3) not vary the width between pipelines
    // (min = max = 32); before 1.3 there is no range to read, so only NVIDIA, whose subgroups are always 32 wide, is trusted
    constexpr VkSubgroupFeatureFlags shuffle = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    const bool fixed32 = v13 ? (p13.minSubgroupSize == 32 && p13.maxSubgroupSize == 32) : base.vendorID == 0x10DE;
    pd.subgroup_shuffle_32 = (sub.supportedOperations & shuffle) == shuffle && (sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && sub.subgroupSize == 32 && fixed32;
}

void DeviceProbe::read_features() {
    // features: float16 and int8 arithmetic (1.2), 16-bit storage (1.1), integer dot product (1.3)
    st16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &st16;
    VkBaseOutStructure* tail = reinterpret_cast<VkBaseOutStructure*>(&st16);
    if (v12) { tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&f12); tail = reinterpret_cast<VkBaseOutStructure*>(&f12); }
    if (v13 || dot_ext) tail->pNext = reinterpret_cast<VkBaseOutStructure*>(&dot);
    api.GetPhysicalDeviceFeatures2(h, &f2);
}

/// Cooperative matrices: the extension, its feature and stages, what its shaders need of the core versions, and the list of shapes.
void DeviceProbe::read_matrix_support() {
    MatrixSupport& s = pd.matrix;
    s.float16 = v12 && f12.shaderFloat16 == VK_TRUE;
    s.int8 = v12 && f12.shaderInt8 == VK_TRUE;
    s.storage8 = v12 && f12.storageBuffer8BitAccess == VK_TRUE;
    s.memory_model = v12 && f12.vulkanMemoryModel == VK_TRUE;
    s.subgroup_min = v13 ? p13.minSubgroupSize : 0;
    s.subgroup_max = v13 ? p13.maxSubgroupSize : 0;
    s.extension = v13 && api.GetPhysicalDeviceCooperativeMatrixPropertiesKHR != nullptr && has_extension(api, h, kExtCooperativeMatrix);
    if (!s.extension) return;
    VkPhysicalDeviceMaintenance4Features m4f{};
    m4f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{};
    cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    cmf.pNext = &m4f;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &cmf;
    api.GetPhysicalDeviceFeatures2(h, &f2);
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmp{};
    cmp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &cmp;
    api.GetPhysicalDeviceProperties2(h, &p2);
    s.feature = cmf.cooperativeMatrix == VK_TRUE && (cmp.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    s.maintenance4 = m4f.maintenance4 == VK_TRUE;
    uint32_t n = 0;
    if (api.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(h, &n, nullptr) != VK_SUCCESS || n == 0) return;
    VkCooperativeMatrixPropertiesKHR one{};
    one.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    s.shapes.assign(n, one);
    if (api.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(h, &n, s.shapes.data()) < 0) n = 0;
    s.shapes.resize(n);
}

// a start lists the devices more than once (the choice of the backend, then the open): a line is said the first time only
static bool said_first(const std::string& line) {
    static std::mutex mu;
    static std::set<std::string> said;
    const std::lock_guard<std::mutex> lock(mu);
    return said.insert(line).second;
}

void DeviceProbe::describe(int index) {
    DeviceDesc& d = pd.desc;
    d.index = index;
    d.vendor_id = base.vendorID;
    d.vendor = base.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? Vendor::Software : vendor_of_id(base.vendorID);
    d.name = base.deviceName;
    if (v12 && drv.driverName[0] != 0) d.driver = std::string(drv.driverName) + (drv.driverInfo[0] ? " " : "") + drv.driverInfo;
    else d.driver = "Vulkan " + std::to_string(VK_API_VERSION_MAJOR(base.apiVersion)) + "." +
                    std::to_string(VK_API_VERSION_MINOR(base.apiVersion));
    d.uuid = identity_hex(idp.deviceUUID, VK_UUID_SIZE);
    if (idp.deviceLUIDValid) d.luid = identity_hex(idp.deviceLUID, VK_LUID_SIZE);
    switch (base.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: d.kind = DeviceKind::Discrete; break;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: d.kind = DeviceKind::Integrated; break;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: d.kind = DeviceKind::Virtual; break;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: d.kind = DeviceKind::Cpu; break;
    default: d.kind = DeviceKind::Unknown; break;
    }
    if (has_pci) {   // domain:bus:device.function in the form the other APIs print it
        char bus[16];
        std::snprintf(bus, sizeof bus, "%04x:%02x:%02x.%x", (unsigned) pcip.pciDomain, (unsigned) pcip.pciBus, (unsigned) pcip.pciDevice, (unsigned) pcip.pciFunction);
        d.bus_id = bus;
    }
    const std::string line = "device " + std::to_string(d.index) + ": " + d.name + ": uuid " + d.uuid + ", " + (has_pci ? "pci address " + d.bus_id : "no pci address (VK_EXT_pci_bus_info is absent)");
    if (said_first(line)) log::info(kLogTag, "%s", line.c_str());
}

void DeviceProbe::read_capabilities() {
    Capabilities& c = pd.desc.caps;
    c.unified_memory = memory_is_unified(pd.memory);
    c.host_visible_device_bytes = host_visible_device_bytes(pd.memory);
    c.f16_arith = v12 && f12.shaderFloat16 == VK_TRUE;
    c.f16_storage = st16.storageBuffer16BitAccess == VK_TRUE;
    c.int8_dot = (v13 || dot_ext) && dot.shaderIntegerDotProduct == VK_TRUE;
    pd.integer_dot = c.int8_dot;
    if (c.int8_dot && !int_dot_shader_built()) c.int8_dot_note = int_dot_shader_note();   // the hardware is there, the shader is not
    pd.integer_dot_ext = c.int8_dot && !v13;
    pd.timeline_semaphores = v12 && f12.timelineSemaphore == VK_TRUE;
    pd.buffer_address = v12 && f12.bufferDeviceAddress == VK_TRUE;
    c.subgroup_size = sub.subgroupSize;
    c.shared_bytes = base.limits.maxComputeSharedMemorySize;
    c.max_buffer_bytes = std::min(pd.max_buffer_bytes, pd.max_allocation_bytes);   // one buffer is one allocation here: the smaller of the two limits
    c.max_storage_range_bytes = base.limits.maxStorageBufferRange;
    c.max_storage_buffers = std::min(base.limits.maxPerStageDescriptorStorageBuffers, base.limits.maxDescriptorSetStorageBuffers);
}

void DeviceProbe::read_memory() {
    Capabilities& c = pd.desc.caps;
    for (uint32_t i = 0; i < pd.memory.memoryHeapCount; ++i)
        if (pd.memory.memoryHeaps[i].flags & kMemoryHeapDeviceLocal) c.total_bytes += pd.memory.memoryHeaps[i].size;
    // free memory: the driver's budget when it has the extension, else the total (nothing of ours allocated yet)
    c.free_bytes = c.total_bytes;
    c.free_source = FreeBytesSource::OwnAllocations;
    if (pd.memory_budget) {
        const MemoryBudget m = device_local_budget(api, h);
        c.budget_ignored = budget_contradicts(m, c.unified_memory, c.total_bytes, 0, platform::available_memory());
        if (!c.budget_ignored) {
            c.free_bytes = m.free;
            c.free_source = FreeBytesSource::Budget;
        }
    }
}

}  // namespace

Outcome Runtime::list_devices() {
    uint32_t n = 0;
    VkResult r = api.EnumeratePhysicalDevices(instance, &n, nullptr);
    if (r != VK_SUCCESS) return {false, vk_text("vkEnumeratePhysicalDevices", r)};
    if (n == 0) return {false, "vkEnumeratePhysicalDevices: no physical device"};
    std::vector<VkPhysicalDevice> handles(n);
    r = api.EnumeratePhysicalDevices(instance, &n, handles.data());
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return {false, vk_text("vkEnumeratePhysicalDevices", r)};
    handles.resize(n);
    for (VkPhysicalDevice h : handles) {
        DeviceProbe probe(*this, h);
        if (!probe.find_compute_family()) continue;   // without a compute queue family the device cannot run a shader and is not listed
        probe.read_properties();
        probe.read_features();
        probe.read_matrix_support();
        probe.describe((int) devices.size());
        probe.read_capabilities();
        probe.read_memory();
        devices.push_back(std::move(probe.pd));
    }
    if (devices.empty()) return {false, "vkEnumeratePhysicalDevices: no device has a compute queue family"};
    return {};
}

}  // namespace basalt::backend::vulkan_detail
