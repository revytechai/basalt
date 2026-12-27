// tests/backend/vulkan_memory_test.cpp - the suballocator: 10,000 small buffers live in a handful of memory blocks, never
// one block each, blocks grow in the named chunk sizes, freed ranges merge and are reused, and a buffer above the
// device's limits is refused with the reason. The pool logic runs under a counting stub first, then on the device.
#include "vulkan_test.hpp"

using namespace vkt;

static constexpr int kSmallBuffers = 10000;
static constexpr uint64_t kSmallBytes = 4096;
static constexpr size_t kHandful = 4;
static constexpr uint64_t kMaxWideTest = 512 * kMiB;   // the largest range above which this test allocates   // the most blocks 10,000 small buffers may take

static void pool_logic() {
    std::vector<uint64_t> sizes;
    size_t dropped = 0;
    Suballocator sub(64, 1024 * kMiB, [&](uint32_t index, uint64_t bytes) { CHECK(index == sizes.size()); sizes.push_back(bytes); return Outcome{}; },
                     [&](uint32_t) { ++dropped; });
    std::vector<Allocation> all;
    for (int i = 0; i < kSmallBuffers; ++i) {
        Allocation a;
        CHECK(sub.allocate(kSmallBytes, a).ok);
        CHECK(a.offset % 64 == 0);
        all.push_back(a);
    }
    std::printf("stub pool: %d buffers of %llu bytes in %zu blocks\n", kSmallBuffers, (unsigned long long) kSmallBytes, sub.block_count());
    CHECK(sub.block_count() <= kHandful);
    CHECK(sub.block_count() < (size_t) kSmallBuffers / 100);
    // no two ranges overlap
    std::vector<Allocation> sorted = all;
    std::sort(sorted.begin(), sorted.end(), [](const Allocation& a, const Allocation& b) { return a.block != b.block ? a.block < b.block : a.offset < b.offset; });
    for (size_t i = 1; i < sorted.size(); ++i)
        if (sorted[i].block == sorted[i - 1].block) CHECK(sorted[i].offset >= sorted[i - 1].offset + sorted[i - 1].bytes);
    for (const Allocation& a : all) sub.release(a);
    CHECK(sub.live_bytes() == 0);
    // everything freed: the whole space comes back as one range per block, so a large range fits without a new block
    const size_t blocks = sub.block_count();
    Allocation big;
    CHECK(sub.allocate(kBlockChunkBytes[0] - 64, big).ok);
    CHECK(sub.block_count() == blocks);
    sub.release(big);
    (void) sizes;
    (void) dropped;
}

static void growth_and_merge() {
    std::vector<uint64_t> sizes;
    Suballocator sub(64, 1024 * kMiB, [&](uint32_t, uint64_t bytes) { sizes.push_back(bytes); return Outcome{}; }, [](uint32_t) {});
    Allocation a;
    // each request is the size of the block it asks for, so it takes the block whole
    for (size_t i = 0; i < kBlockChunkCount + 1; ++i) CHECK(sub.allocate(kBlockChunkBytes[std::min(i, kBlockChunkCount - 1)], a).ok);
    CHECK(sizes.size() == kBlockChunkCount + 1);
    for (size_t i = 0; i < sizes.size(); ++i) CHECK(sizes[i] == kBlockChunkBytes[std::min(i, kBlockChunkCount - 1)]);
    // a request above the chunk gets a block of its own size; above the cap it is refused with a reason
    Allocation huge;
    CHECK(sub.allocate(512 * kMiB, huge).ok && sizes.back() == 512 * kMiB);
    const Outcome refused = sub.allocate(2048 * kMiB, huge);
    CHECK(!refused.ok && has(refused.why, "larger than the largest block"));

    // merging: three neighbours freed out of order leave one range that holds all three
    Suballocator two(64, 1024 * kMiB, [](uint32_t, uint64_t) { return Outcome{}; }, [](uint32_t) {});
    Allocation x, y, z, w;
    CHECK(two.allocate(1000, x).ok && two.allocate(1000, y).ok && two.allocate(1000, z).ok);
    two.release(x);
    two.release(z);
    two.release(y);
    CHECK(two.allocate(x.bytes + y.bytes + z.bytes, w).ok);
    CHECK(w.block == 0 && w.offset == 0);
    CHECK(two.block_count() == 1);
}

static void on_device(Env& e) {
    VulkanDevice& dev = *e.dev;
    const uint32_t before = dev.memory_blocks();
    std::vector<Buffer> bufs(kSmallBuffers);
    for (Buffer& b : bufs) CHECK(dev.alloc(kSmallBytes, false, b).ok);
    const uint32_t used = dev.memory_blocks() - before;
    std::printf("device: %d buffers of %llu bytes in %u vkAllocateMemory calls (live buffers %llu)\n", kSmallBuffers,
                (unsigned long long) kSmallBytes, used, (unsigned long long) dev.live_buffers());
    CHECK(used <= kHandful);
    CHECK(dev.live_buffers() == (uint64_t) kSmallBuffers);
    // the buffers work: a few of them hold their own bytes
    for (int i : {0, 4999, 9999}) {
        std::vector<uint8_t> in(kSmallBytes, (uint8_t) (i % 251 + 1)), out(kSmallBytes, 0);
        CHECK(dev.upload(bufs[i], 0, in.data(), in.size(), dev.queue()).ok);
        CHECK(dev.download(bufs[i], 0, out.data(), out.size(), dev.queue()).ok);
        CHECK(in == out);
    }
    for (Buffer& b : bufs) dev.free(b);
    CHECK(dev.live_buffers() == 0);
    // a buffer above one binding's range is allowed (the ops bind it as several ranges); one above the buffer limit is refused
    // with the limit named
    const Capabilities& c = dev.desc().caps;
    Buffer wide;
    if (c.max_storage_range_bytes < kMaxWideTest) {   // a real GPU's range (4 GiB) would be a 4 GiB allocation: not made here
        const Outcome wide_o = dev.alloc(c.max_storage_range_bytes + 1, false, wide);
        CHECK_MSG(wide_o.ok, "a buffer one byte above maxStorageBufferRange (%llu): %s", (unsigned long long) c.max_storage_range_bytes, wide_o.why.c_str());
        dev.free(wide);
    } else {
        std::printf("a buffer above maxStorageBufferRange (%llu) is not allocated here: it would fill memory\n", (unsigned long long) c.max_storage_range_bytes);
    }
    Buffer over;
    const Outcome o = dev.alloc(c.max_buffer_bytes + 1, false, over);
    std::printf("over the buffer limit: %s\n", o.why.c_str());
    CHECK(!o.ok && has(o.why, "maxBufferSize") && has(o.why, "maxMemoryAllocationSize"));

    // free memory: said where it comes from; without a budget it is the total minus what this device allocated itself
    std::printf("caps: total %llu, free %llu, source %d\n", (unsigned long long) c.total_bytes, (unsigned long long) c.free_bytes, (int) c.free_source);
    CHECK(c.free_source != FreeBytesSource::Unknown);
    CHECK(dev.free_bytes() <= c.total_bytes);
    dev.set_budget_for_test(false);
    const uint64_t before_free = dev.free_bytes(), before_own = dev.memory_allocated_bytes();
    CHECK(before_own > 0);   // the staging block of the copies above is ours
    CHECK_MSG(before_free == c.total_bytes - before_own, "free %llu, expected total - own = %llu", (unsigned long long) before_free,
              (unsigned long long) (c.total_bytes - before_own));
    Buffer big;
    CHECK(dev.alloc(kBlockChunkBytes[kBlockChunkCount - 1] + kMiB, false, big).ok);   // above the largest chunk: a block of its own
    const uint64_t after_own = dev.memory_allocated_bytes();
    CHECK_MSG(after_own >= before_own + kBlockChunkBytes[kBlockChunkCount - 1] + kMiB, "own allocations %llu -> %llu", (unsigned long long) before_own, (unsigned long long) after_own);
    CHECK(dev.free_bytes() == c.total_bytes - after_own);
    dev.free(big);
}

// The device's scratch buffer: it is freed and made bigger while queued work may still read it, so the memory it held must not be
// handed out again (the range is held until the next drain). The device frees its own buffer behind its own queued work here.
static void scratch_freed_behind_queued_work(Env& e) {
    VulkanDevice& dev = *e.dev;
    constexpr uint64_t kSmall = 1 << 20;   // the scratch's least size
    const uint64_t kElems = kSmall / sizeof(float);
    const OpTable& t = dev.ops();
    if (!t.add) {
        std::printf("SKIP: the device has no add op\n");
        return;
    }
    Buffer scratch, dst;
    CHECK(dev.scratch_buffer(kSmall, scratch).ok);
    CHECK(dev.alloc(kSmall, false, dst).ok);
    CHECK(dev.fill_async(dev.queue(), scratch, 0, kSmall, 0x3f800000u).ok);   // 1.0f in the scratch
    CHECK(dev.fill_async(dev.queue(), dst, 0, kSmall, 0u).ok);
    CHECK(dev.sync().ok);
    Binding old_range;
    CHECK(dev.binding_of(scratch, old_range).ok);
    // from now on the commands are gathered: nothing is submitted until the host waits for the device
    CHECK(dev.set_batching(true).ok);
    const Span src{scratch, 0, kElems, Dtype::F32}, sum{dst, 0, kElems, Dtype::F32};
    CHECK(t.add(dev, dev.queue(), sum, src).ok);   // the queued command reads the scratch
    // the scratch grows: the old one is freed while that command may still read it
    Buffer bigger;
    CHECK(dev.scratch_buffer(4 * kSmall, bigger).ok);
    CHECK_MSG(dev.deferred_buffers() == 1, "the scratch freed while queued work may read it must be held until the next drain (%llu held)",
              (unsigned long long) dev.deferred_buffers());
    // a buffer of the old size must not land on the range the scratch held
    Buffer probe;
    CHECK(dev.alloc(kSmall, false, probe).ok);
    Binding new_range;
    CHECK(dev.binding_of(probe, new_range).ok);
    const bool handed_out = new_range.buffer == old_range.buffer && new_range.offset < old_range.offset + old_range.range &&
                            old_range.offset < new_range.offset + new_range.range;
    CHECK_MSG(!handed_out, "the memory of the scratch that queued work may read was handed out again (the old range %llu+%llu, the new one %llu+%llu)",
              (unsigned long long) old_range.offset, (unsigned long long) old_range.range, (unsigned long long) new_range.offset, (unsigned long long) new_range.range);
    // the host writes over the new buffer (where the device's memory is the host's): the queued command must still read the scratch's own bytes
    if (probe.host != nullptr) {
        float* p = static_cast<float*>(probe.host);
        for (uint64_t i = 0; i < kElems; ++i) p[i] = 100.0f;
    }
    CHECK(dev.sync().ok);
    const std::vector<float> got = download_floats(dev, sum);
    CHECK_MSG(!got.empty() && got[0] == 1.0f, "the queued command read %f, not the scratch's own 1.0f", got.empty() ? 0.0 : (double) got[0]);
    CHECK(dev.set_batching(false).ok);
    dev.free(dst);
    dev.free(probe);
}

int main() {
    pool_logic();
    growth_and_merge();
    Env e;
    open_or_skip(e);
    on_device(e);
    scratch_freed_behind_queued_work(e);
    return finish("vulkan_memory_test");
}
