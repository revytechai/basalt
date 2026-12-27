// tests/backend/vulkan_copy_rows_test.cpp - the copy_rows op: a strided copy of rows in one dispatch. The sparse-attention layer split each head's gated query row (the first half of 2 x head_dim)
// into the query with a copy a head (a copy a row of the batch): 16 commands a layer for one token, 256 for a chunk of 16 rows. One dispatch moves the same values: compared bit for bit with
// the host's strided copy at the model's shape (n = 128, strides 256 and 128) and others, with the offsets nonzero, and the values around the copied ones left alone.
#include "vulkan_test.hpp"

#include <cstring>

using namespace vkt;

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.copy_rows != nullptr, "copy_rows")) return finish("vulkan_copy_rows_test");
    struct Shape { int rows, n, dst_stride, src_stride; uint64_t dst_off, src_off; };
    const Shape shapes[] = {
        {16, 128, 128, 256, 0, 0},          // one token: the model's heads
        {256, 128, 128, 256, 0, 0},         // a chunk of 16 rows x 16 heads
        {16, 128, 128, 256, 5, 3},          // offsets that are not aligned to anything
        {1, 1, 1, 1, 0, 0},
        {7, 33, 40, 65, 11, 2},             // a width and strides that no workgroup size divides
        {300, 64, 64, 64, 0, 0},            // a plain copy
        {3, 1000, 1024, 2048, 1, 1},        // a row wider than a workgroup
    };
    for (const Shape& s : shapes) {
        const uint64_t src_n = s.src_off + (uint64_t) (s.rows - 1) * s.src_stride + s.n + 7, dst_n = s.dst_off + (uint64_t) (s.rows - 1) * s.dst_stride + s.n + 7;
        const std::vector<float> src_h = random_floats((size_t) src_n, -3.0f, 3.0f, 100 + (uint32_t) s.rows), dst_h = random_floats((size_t) dst_n, 5.0f, 9.0f, 200 + (uint32_t) s.n);
        Span src = upload_floats(dev, src_h), dst = upload_floats(dev, dst_h);
        Span sub_src = src, sub_dst = dst;
        sub_src.offset = s.src_off;
        sub_src.count = src_n - s.src_off;
        sub_dst.offset = s.dst_off;
        sub_dst.count = dst_n - s.dst_off;
        const Outcome o = t.copy_rows(dev, dev.queue(), sub_dst, sub_src, s.rows, s.n, s.dst_stride, s.src_stride);
        CHECK_MSG(o.ok, "copy_rows rows %d n %d: %s", s.rows, s.n, o.why.c_str());
        if (o.ok) {
            std::vector<float> want = dst_h;
            for (int r = 0; r < s.rows; ++r)
                for (int i = 0; i < s.n; ++i) want[(size_t) (s.dst_off + (uint64_t) r * s.dst_stride + i)] = src_h[(size_t) (s.src_off + (uint64_t) r * s.src_stride + i)];
            const std::vector<float> got = download_floats(dev, dst);
            CHECK_MSG(got.size() == want.size() && std::memcmp(got.data(), want.data(), want.size() * 4) == 0, "copy_rows rows %d n %d strides %d/%d offsets %llu/%llu: not the host's copy, bit for bit", s.rows,
                      s.n, s.dst_stride, s.src_stride, (unsigned long long) s.dst_off, (unsigned long long) s.src_off);
        }
        dev.free(src.buf);
        dev.free(dst.buf);
    }
    // every bit pattern arrives unchanged (the shader moves 32-bit words, not floats): quiet and signaling NaNs with payloads, both signs, denormals, signed zeros, infinities
    {
        const uint32_t patterns[] = {0x7FC00000u, 0xFFC00000u, 0x7FC12345u, 0x7F800001u, 0xFFBFFFFFu, 0x00000001u, 0x807FFFFFu, 0x00400000u, 0x80000000u, 0x00000000u, 0x7F800000u, 0xFF800000u};
        const int n = (int) (sizeof patterns / sizeof patterns[0]);
        std::vector<float> src_h((size_t) n * 2, 1.0f), dst_h((size_t) n * 2, 3.0f);
        for (int i = 0; i < n; ++i) std::memcpy(&src_h[(size_t) i], &patterns[i], 4);
        Span src = upload_floats(dev, src_h), dst = upload_floats(dev, dst_h);
        const Outcome o = t.copy_rows(dev, dev.queue(), dst, src, 1, n, n, n);
        CHECK_MSG(o.ok, "copy_rows of special values: %s", o.why.c_str());
        const std::vector<float> got = download_floats(dev, dst);
        int differ = 0;
        for (int i = 0; i < n; ++i) differ += std::memcmp(&got[(size_t) i], &patterns[i], 4) != 0;
        CHECK_MSG(differ == 0, "copy_rows changed %d of %d special bit patterns (NaN payloads, denormals, signed zeros, infinities)", differ, n);
        dev.free(src.buf);
        dev.free(dst.buf);
    }
    // refusals: a span too short for the rows, a stride shorter than the row
    {
        Span a = upload_floats(dev, std::vector<float>(100, 1.0f)), b = upload_floats(dev, std::vector<float>(100, 2.0f));
        Outcome o = t.copy_rows(dev, dev.queue(), a, b, 10, 20, 20, 20);   // needs 9 * 20 + 20 = 200
        CHECK(!o.ok);
        o = t.copy_rows(dev, dev.queue(), a, b, 4, 20, 10, 20);            // dst rows would overlap each other
        CHECK(!o.ok && has(o.why, "stride"));
        dev.free(a.buf);
        dev.free(b.buf);
    }
    std::printf("copy_rows: %zu shapes, every value the host's strided copy, the values around them untouched\n", sizeof shapes / sizeof shapes[0]);
    return finish("vulkan_copy_rows_test");
}
