// tests/backend/vulkan_pipeline_cache_test.cpp - the pipeline cache on disk. A cold device creates its pipelines and saves the cache; a
// warm one starts from that file (a non-zero size loaded) and, where the driver reports it, takes every pipeline from it; a file that
// is damaged (garbage, truncated, one flipped byte) is ignored with its reason, and the device works. The directory is the test's own,
// never the user's; the platform's default is named from the product constant.
#include "vulkan_test.hpp"

#include "basalt/platform/system.hpp"
#include "vk_common.hpp"

#include <filesystem>
#include <fstream>
#include <string>

using namespace vkt;
namespace fs = std::filesystem;

// one directory a process: the lavapipe entry and the GPU's run this program at the same time from the same place
static const std::string kDir = "vulkan-cache-test-dir-" + std::to_string(basalt::platform::process_id());
// A driver's cache blob is at least its 32-byte header (VkPipelineCacheHeaderVersionOne); lavapipe stores nothing more, so a cache that
// holds only that cannot show a hit and the test says so instead of claiming one.
static constexpr uint64_t kDriverHeaderBytes = 32;
static constexpr size_t kSmallestDamageable = 32;

static void run_ops(VulkanDevice& dev) {
    bool ok = true;
    Span x = upload_floats(dev, random_floats(1024, -1, 1, 1), &ok), y = upload_floats(dev, random_floats(1024, -1, 1, 2), &ok);
    CHECK(ok);
    CHECK(dev.ops().scale(dev, dev.queue(), x, 2.0f).ok);
    CHECK(dev.ops().add(dev, dev.queue(), x, y).ok);
    CHECK(dev.ops().silu(dev, dev.queue(), x).ok);
    Span m;
    m.buf = x.buf; m.count = 1024;
    CHECK(dev.ops().softmax_rows(dev, dev.queue(), x, 4, 256, y).ok);
    CHECK(dev.sync().ok);
    dev.free(x.buf); dev.free(y.buf);
}

struct Opened {
    std::unique_ptr<VulkanBackend> backend = std::make_unique<VulkanBackend>();
    std::unique_ptr<VulkanDevice> dev;
};
static bool open(Opened& o, const std::string& dir) {
    o.backend->set_cache_directory(dir);
    const Outcome r = o.backend->open_vulkan(0, o.dev);
    if (!r.ok) no_device("vulkan device 0 does not open", r.why);
    return true;
}

/// The file name follows the device and the driver, never an index: two devices, or one device under two drivers, never share a cache.
static void file_names() {
    using basalt::backend::vulkan_detail::pipeline_cache_file_name;
    uint8_t uuid_a[VK_UUID_SIZE] = {1, 2, 3}, uuid_b[VK_UUID_SIZE] = {1, 2, 4};
    const std::string base = pipeline_cache_file_name(0x10DE, 0x2E12, 0x1000, uuid_a);
    std::printf("cache file name: %s\n", base.c_str());
    CHECK(base == pipeline_cache_file_name(0x10DE, 0x2E12, 0x1000, uuid_a));                  // stable
    CHECK(base != pipeline_cache_file_name(0x1002, 0x2E12, 0x1000, uuid_a));                  // another vendor
    CHECK(base != pipeline_cache_file_name(0x10DE, 0x2E13, 0x1000, uuid_a));                  // another device of the vendor
    CHECK(base != pipeline_cache_file_name(0x10DE, 0x2E12, 0x1001, uuid_a));                  // another driver version
    CHECK(base != pipeline_cache_file_name(0x10DE, 0x2E12, 0x1000, uuid_b));                  // another pipelineCacheUUID
    CHECK(base.find("10de") != std::string::npos && base.find("2e12") != std::string::npos);   // the ids are readable in the name
    CHECK(base.find('/') == std::string::npos && base.find("..") == std::string::npos);        // a file name, whatever the ids
}

int main() {
    file_names();
    fs::remove_all(kDir);
    std::string path;
    uint64_t created_cold = 0;
    {   // cold: no file; the pipelines are made, then saved when the device goes
        Opened c;
        open(c, kDir);
        path = c.dev->pipeline_cache_path();
        CHECK_MSG(!path.empty() && path.find(kDir) == 0, "the cache path '%s' is not under the directory", path.c_str());
        CHECK(c.dev->pipeline_cache_loaded_bytes() == 0 && c.dev->pipeline_cache_ignored().empty());
        run_ops(*c.dev);
        created_cold = c.dev->pipelines_created();
        std::printf("cold: %llu pipelines created, cache %llu bytes, file %s\n", (unsigned long long) created_cold, (unsigned long long) c.dev->pipeline_cache_bytes(), path.c_str());
        CHECK(created_cold >= 4);
        CHECK(c.dev->pipeline_cache_bytes() > 0);
    }
    CHECK_MSG(fs::exists(path) && fs::file_size(path) > 0, "no cache file written to %s", path.c_str());
    {   // warm: starts from the file
        Opened w;
        open(w, kDir);
        run_ops(*w.dev);
        std::printf("warm: loaded %llu bytes, %llu pipelines created, %llu from the cache (feedback %s)\n", (unsigned long long) w.dev->pipeline_cache_loaded_bytes(),
                    (unsigned long long) w.dev->pipelines_created(), (unsigned long long) w.dev->pipeline_cache_hits(), w.dev->has_pipeline_feedback() ? "reported" : "not reported");
        CHECK(w.dev->pipeline_cache_loaded_bytes() > 0);
        CHECK(w.dev->pipelines_created() == created_cold);
        CHECK(w.dev->pipeline_cache_ignored().empty());
        if (w.dev->pipeline_cache_loaded_bytes() <= kDriverHeaderBytes) std::printf("this driver stores no compiled pipelines in its cache (%llu bytes, its header): hits cannot be shown here, only on a driver that does\n", (unsigned long long) w.dev->pipeline_cache_loaded_bytes());
        else if (w.dev->has_pipeline_feedback()) CHECK_MSG(w.dev->pipeline_cache_hits() == w.dev->pipelines_created(), "%llu of %llu pipelines came from the cache", (unsigned long long) w.dev->pipeline_cache_hits(), (unsigned long long) w.dev->pipelines_created());
    }
    {   // another process is writing its cache under the name without a process number: this one's save neither takes that file nor writes into it, and leaves no temporary file of its own
        const std::string theirs = path + ".tmp", half = "half of another process's cache";
        std::ofstream(theirs, std::ios::binary) << half;
        {
            Opened c;
            open(c, kDir);
        }
        std::string now;
        std::ifstream in(theirs, std::ios::binary);
        now.assign(std::istreambuf_iterator<char>(in), {});
        in.close();
        CHECK_MSG(now == half, "the other process's temporary file holds %zu bytes, not its own %zu", now.size(), half.size());
        fs::remove(theirs);
        int files = 0;
        for (const auto& f : fs::directory_iterator(kDir)) files += f.is_regular_file() ? 1 : 0;
        CHECK_MSG(files == 1, "%d files in the cache directory, not the cache alone", files);
    }
    {   // a file over the bound (256 MiB; a hole, it takes no room on the disk) is ignored for its size, before it is read
        const std::string good = path + ".good";
        fs::rename(path, good);
        { std::ofstream make(path, std::ios::binary); }
        fs::resize_file(path, (256ull << 20) + 1);
        {
            Opened c;
            open(c, kDir);
            CHECK_MSG(c.dev->pipeline_cache_ignored().find("larger") != std::string::npos, "a file over the bound: '%s'", c.dev->pipeline_cache_ignored().c_str());
        }
        fs::rename(good, path);
    }
    // damaged files: each is ignored with a reason, the device still works and writes a good cache back
    const struct { const char* name; int kind; } damage[] = {{"garbage", 0}, {"truncated", 1}, {"one flipped byte", 2}, {"empty", 3}};
    for (const auto& d : damage) {
        std::string bytes;
        {
            std::ifstream in(path, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(in), {});
        }
        if (bytes.size() < kSmallestDamageable + 24) { std::printf("FAIL: the cache file is too small to damage (%zu bytes)\n", bytes.size()); ++g_fail; break; }
        if (d.kind == 0) bytes.assign(bytes.size(), 'x');
        if (d.kind == 1) bytes.resize(bytes.size() / 2);
        if (d.kind == 2) bytes[bytes.size() / 2] ^= 0x40;
        if (d.kind == 3) bytes.clear();
        { std::ofstream out(path, std::ios::binary | std::ios::trunc); out.write(bytes.data(), (std::streamsize) bytes.size()); }
        Opened c;
        open(c, kDir);
        run_ops(*c.dev);
        std::printf("%s: ignored (%s); loaded %llu bytes; the device ran its ops\n", d.name, c.dev->pipeline_cache_ignored().c_str(), (unsigned long long) c.dev->pipeline_cache_loaded_bytes());
        CHECK_MSG(!c.dev->pipeline_cache_ignored().empty(), "%s: the file was not reported as ignored", d.name);
        CHECK(c.dev->pipeline_cache_loaded_bytes() == 0);
        CHECK(c.dev->pipelines_created() == created_cold);
    }
    {   // after the damaged runs the file is good again
        Opened w;
        open(w, kDir);
        CHECK(w.dev->pipeline_cache_ignored().empty() && w.dev->pipeline_cache_loaded_bytes() > 0);
    }
    // the default directory: the platform's, with the product constant in it; nothing is created by asking
    const std::string def = basalt::backend::vulkan_detail::platform_cache_directory();
    std::printf("default cache directory: %s\n", def.c_str());
    CHECK(!def.empty() && def.find(basalt::backend::vulkan_detail::kProductName) != std::string::npos);
    fs::remove_all(kDir);
    return finish("vulkan_pipeline_cache_test");
}
