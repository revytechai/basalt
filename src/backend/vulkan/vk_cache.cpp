// src/backend/vulkan/vk_cache.cpp - the pipeline cache on disk.
//
// One file per device and driver (named from the vendor id, device id, driver version and pipelineCacheUUID) under the cache directory: the platform's cache directory with the
// product name last, unless the caller names one. The file is a small header (magic, version, payload size, an FNV-1a checksum)
// and the driver's cache blob. A file that fails any check is not given to the driver: it is ignored, the reason is logged and
// kept, and the device starts with an empty cache. The file is written to a temporary name of the process's own and renamed, so a crash
// never leaves half of one and two processes never write into the same.
#include "vk_device.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include "vk_common.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace basalt::backend::vulkan_detail {

namespace {

namespace fs = std::filesystem;

constexpr char kMagic[4] = {'P', 'L', 'C', '1'};
constexpr uint32_t kFormatVersion = 1;
constexpr uint64_t kMaxCacheBytes = 256ull << 20;   // a file larger than this is not a pipeline cache of ours
constexpr uint64_t kFnvOffset = 1469598103934665603ull, kFnvPrime = 1099511628211ull;

struct FileHeader {
    char magic[4];
    uint32_t version;
    uint64_t payload_bytes;
    uint64_t checksum;
};
static_assert(sizeof(FileHeader) == 24, "the cache file header is 24 bytes");

uint64_t fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
    return h;
}

std::string uuid_text(const uint8_t* u) {
    static const char* hex = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < VK_UUID_SIZE; ++i) { s += hex[u[i] >> 4]; s += hex[u[i] & 15]; }
    return s;
}

}  // namespace

std::string pipeline_cache_file_name(uint32_t vendor_id, uint32_t device_id, uint32_t driver_version, const uint8_t* cache_uuid) {
    char ids[64];
    std::snprintf(ids, sizeof ids, "%04x-%04x-%08x", (unsigned) vendor_id, (unsigned) device_id, (unsigned) driver_version);
    return std::string("pipelines-") + ids + "-" + uuid_text(cache_uuid) + ".bin";
}

std::string platform_cache_directory() {
    const std::string base = platform::user_cache_dir();
    return base.empty() ? "" : base + "/" + kProductName;
}

void VulkanDevice::load_pipeline_cache(const std::string& cache_dir) {
    const std::string dir = cache_dir.empty() ? platform_cache_directory() : cache_dir;
    std::vector<uint8_t> payload;
    if (!dir.empty()) {
        cache_path_ = dir + "/" + pipeline_cache_file_name(pd_.desc.vendor_id, pd_.device_id, pd_.driver_version, pd_.cache_uuid);
        std::error_code ec;
        if (fs::exists(cache_path_, ec)) {
            const uint64_t size = fs::file_size(cache_path_, ec);   // looked at before a byte is read: a file of any size may lie there
            const bool too_large = !ec && size > kMaxCacheBytes;
            std::vector<uint8_t> all(ec || too_large ? 0 : (size_t) size);
            std::ifstream in(cache_path_, std::ios::binary);
            if (!all.empty()) in.read(reinterpret_cast<char*>(all.data()), (std::streamsize) all.size());
            all.resize((size_t) std::max<std::streamsize>(in.gcount(), 0));
            FileHeader h{};
            if (too_large) cache_ignored_ = "the file is larger than a cache of ours can be";
            else if (all.empty()) cache_ignored_ = "the file is empty";
            else if (all.size() < sizeof h) cache_ignored_ = "the file is truncated or not a cache of ours";
            else {
                std::memcpy(&h, all.data(), sizeof h);
                if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0) cache_ignored_ = "the file does not begin with the cache's magic";
                else if (h.version != kFormatVersion) cache_ignored_ = "the file is of another format version";
                else if (h.payload_bytes != all.size() - sizeof h) cache_ignored_ = "the file's size does not match its header";
                else if (fnv1a(all.data() + sizeof h, all.size() - sizeof h) != h.checksum) cache_ignored_ = "the file's checksum does not match";
                else payload.assign(all.begin() + sizeof h, all.end());
            }
            if (!cache_ignored_.empty()) log::info(kLogTag, "pipeline cache %s ignored: %s", cache_path_.c_str(), cache_ignored_.c_str());
        }
    }
    VkPipelineCacheCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    ci.initialDataSize = payload.size();
    ci.pInitialData = payload.empty() ? nullptr : payload.data();
    VkResult r = api_.CreatePipelineCache(device_, &ci, nullptr, &cache_);
    if (r != VK_SUCCESS) {   // the cache is an optimisation: say so and go on without one
        log::info(kLogTag, "pipeline cache not created: %s", result_name(r));
        cache_ = VK_NULL_HANDLE;
        return;
    }
    cache_loaded_bytes_ = payload.size();
}

uint64_t VulkanDevice::pipeline_cache_bytes() {
    size_t n = 0;
    if (cache_ == VK_NULL_HANDLE || api_.GetPipelineCacheData(device_, cache_, &n, nullptr) != VK_SUCCESS) return 0;
    return n;
}

void VulkanDevice::save_pipeline_cache() {
    if (cache_ == VK_NULL_HANDLE || cache_path_.empty() || lost()) return;
    size_t n = 0;
    if (api_.GetPipelineCacheData(device_, cache_, &n, nullptr) != VK_SUCCESS || n == 0) return;
    std::vector<uint8_t> data(n);
    if (api_.GetPipelineCacheData(device_, cache_, &n, data.data()) < 0) return;
    data.resize(n);
    FileHeader h{};
    std::memcpy(h.magic, kMagic, sizeof kMagic);
    h.version = kFormatVersion;
    h.payload_bytes = data.size();
    h.checksum = fnv1a(data.data(), data.size());
    std::error_code ec;
    fs::create_directories(fs::path(cache_path_).parent_path(), ec);
    const std::string tmp = cache_path_ + "." + std::to_string((long long) platform::process_id()) + ".tmp";   // a process's own: two that save at once never write into one file
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&h), sizeof h);
        out.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
        if (!out) { log::info(kLogTag, "pipeline cache not saved to %s", cache_path_.c_str()); fs::remove(tmp, ec); return; }
    }
    fs::rename(tmp, cache_path_, ec);
    if (!ec) return;
    log::info(kLogTag, "pipeline cache not saved to %s: %s", cache_path_.c_str(), ec.message().c_str());
    fs::remove(tmp, ec);
}

}  // namespace basalt::backend::vulkan_detail
