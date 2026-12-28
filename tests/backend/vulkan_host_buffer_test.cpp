// tests/backend/vulkan_host_buffer_test.cpp - host memory the device reads and writes without a copy: memory the backend
// allocates host-visible, and an existing page-aligned range imported through VK_EXT_external_memory_host.
#include "vulkan_test.hpp"

#include <cstdlib>

using namespace vkt;

static constexpr size_t kElements = 16384;                 // 64 KiB: four pages
static constexpr size_t kPage = 4096;
static constexpr int kRounds = 64;

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& vdev = *e.dev;
    Device& dev = vdev;   // every call below is through the neutral interface
    Queue& q = dev.queue();

    // memory the backend allocates: host visible and coherent, a shader scales it in place
    {
        HostBuffer hb;
        Outcome o = dev.alloc_host(kElements * sizeof(float), hb);
        CHECK_MSG(o.ok, "alloc_host: %s", o.why.c_str());
        CHECK(hb.ptr != nullptr && hb.bytes >= kElements * sizeof(float) && hb.device_readable);
        if (hb.ptr != nullptr) {
            float* p = static_cast<float*>(hb.ptr);
            for (size_t i = 0; i < kElements; ++i) p[i] = (float) i;
            Buffer b;
            CHECK_MSG((o = dev.host_as_buffer(hb, b)).ok, "host_as_buffer: %s", o.why.c_str());
            Span s;
            s.buf = b;
            s.count = kElements;
            CHECK((o = dev.ops().scale(dev, q, s, 2.0f)).ok);
            CHECK((o = dev.sync()).ok);
            size_t bad = 0;
            for (size_t i = 0; i < kElements; ++i) bad += p[i] != 2.0f * (float) i;
            CHECK_MSG(bad == 0, "the shader's writes did not reach the host memory: %zu wrong", bad);
            dev.free_host(hb);
        }
    }

    // a range the caller owns, imported: read by a shader with no copy
    if (!vdev.has_host_import()) {
        std::printf("SKIP (import part): the device lacks VK_EXT_external_memory_host (%s)\n", dev.desc().name.c_str());
        if (dev.desc().name.find("llvmpipe") != std::string::npos) CHECK_MSG(false, "lavapipe is expected to have it");
        return finish("vulkan_host_buffer_test");
    }
    const size_t align = vdev.host_import_alignment();
    std::printf("minImportedHostPointerAlignment: %zu\n", align);
    CHECK(align >= 1 && (align & (align - 1)) == 0);
    void* raw = nullptr;
    CHECK(posix_memalign(&raw, std::max(align, kPage), kElements * sizeof(float)) == 0);
    float* mine = static_cast<float*>(raw);
    for (size_t i = 0; i < kElements; ++i) mine[i] = (float) (i % 97) - 40.0f;
    const std::vector<float> original(mine, mine + kElements);

    // refused with the alignment named: a misaligned address, a size that is not a multiple
    HostBuffer bad_ptr, bad_size;
    Outcome o = dev.register_host(mine + 2, 4096, bad_ptr);
    std::printf("misaligned address: %s\n", o.why.c_str());
    CHECK(!o.ok && has(o.why, "minImportedHostPointerAlignment"));
    o = dev.register_host(mine, kElements * sizeof(float) - 4, bad_size);
    std::printf("size not a multiple: %s\n", o.why.c_str());
    CHECK(!o.ok && has(o.why, "minImportedHostPointerAlignment"));

    HostBuffer reg;
    o = dev.register_host(mine, kElements * sizeof(float), reg);
    CHECK_MSG(o.ok, "register_host: %s", o.why.c_str());
    if (o.ok) {
        CHECK(reg.ptr == mine && reg.device_readable);
        Buffer imported;
        CHECK((o = dev.host_as_buffer(reg, imported)).ok);
        // add(dst, src): dst = 1.0 + the imported values, read straight from the caller's memory
        std::vector<float> ones(kElements, 1.0f);
        Span dst = upload_floats(dev, ones);
        Span src;
        src.buf = imported;
        src.count = kElements;
        CHECK((o = dev.ops().add(dev, q, dst, src)).ok);
        const std::vector<float> got = download_floats(dev, dst);
        size_t wrong = 0;
        for (size_t i = 0; i < kElements; ++i) wrong += got[i] != 1.0f + original[i];
        CHECK_MSG(wrong == 0, "%zu elements read from the imported memory are wrong", wrong);
        std::printf("a shader read %zu floats of caller-owned memory with no copy: %zu wrong\n", kElements, wrong);
        // and write: the caller's memory changes
        Span whole = src;
        CHECK((o = dev.ops().scale(dev, q, whole, -1.0f)).ok);
        CHECK((o = dev.sync()).ok);
        wrong = 0;
        for (size_t i = 0; i < kElements; ++i) wrong += mine[i] != -original[i];
        CHECK_MSG(wrong == 0, "the shader's writes did not reach the caller's memory: %zu wrong", wrong);
        // again and again: without the barrier to the host in sync() a GB10 showed old values in about one start of this program in 100
        const uint64_t barriers = vdev.host_barrier_commands();
        for (int round = 0; round < kRounds; ++round) {
            for (size_t i = 0; i < kElements; ++i) mine[i] = (float) (i + 1 + (size_t) round);
            CHECK((o = dev.ops().scale(dev, q, whole, -1.0f)).ok);
            CHECK((o = dev.sync()).ok);
            wrong = 0;
            for (size_t i = 0; i < kElements; ++i) wrong += mine[i] != -(float) (i + 1 + (size_t) round);
            CHECK_MSG(wrong == 0, "round %d: the shader's writes did not reach the caller's memory: %zu wrong", round, wrong);
        }
        CHECK_MSG(vdev.host_barrier_commands() == barriers + kRounds, "a sync() after a shader's write records one barrier to the host: %llu for %d rounds", (unsigned long long) (vdev.host_barrier_commands() - barriers), kRounds);
        CHECK((o = dev.sync()).ok);   // nothing new was written: no barrier
        CHECK(vdev.host_barrier_commands() == barriers + kRounds);
        dev.free_host(reg);
        dev.free(dst.buf);
    }
    std::free(raw);
    return finish("vulkan_host_buffer_test");
}
