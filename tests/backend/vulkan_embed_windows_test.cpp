// tests/backend/vulkan_embed_windows_test.cpp - the embedding gather over a table above one binding: 262,144 rows (a real vocabulary)
// of f16 and of Q8_0, larger than lavapipe's 128 MiB maxStorageBufferRange, read in windows by rows. Ids at and around each window's
// edge, ids repeated, and ids outside the table (a row of zeros).
#include "vulkan_q8.hpp"

#include <algorithm>

using namespace vkt;

static constexpr int kRows = 262144;
static constexpr int kDimF16 = 320;   // 262144 * 320 * 2 = 160 MiB
static constexpr int kDimQ8 = 512;    // 262144 * 512 / 32 * 34 = 136 MiB

static float f16_value(int row, int e) { return from_half(to_half((float) (((row * 131 + e * 17) % 255) - 127) / 127.0f)); }
static float q8_input(int row, int e) { return (float) (((row * 29 + e * 13) % 251) - 125) / 125.0f; }

// a table of `bytes` bytes (`count` elements of `dtype`) on the device
static Span upload_table(VulkanDevice& dev, const void* data, size_t bytes, uint64_t count, Dtype dtype, const char* what) {
    Buffer tb;
    CHECK_MSG(dev.alloc((bytes + 3) / 4 * 4, false, tb).ok, "the %s table does not allocate", what);
    CHECK(dev.upload(tb, 0, data, bytes, dev.queue()).ok);
    Span table;
    table.buf = tb; table.count = count; table.dtype = dtype;
    return table;
}

// the gather of `ids` from the table, `dim` floats to a row, into an output filled with a marker value
static Outcome gather_ids(VulkanDevice& dev, const Span& table, const std::vector<int32_t>& ids, int dim, Span& sids, Span& out) {
    bool ok = true;
    sids = upload_ints(dev, ids, &ok);
    out = upload_floats(dev, std::vector<float>(ids.size() * dim, -9.0f), &ok);
    return dev.ops().embed_gather(dev, dev.queue(), table, sids, out, (int) ids.size(), dim);
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (!op_present(dev, dev.ops().embed_gather != nullptr, "embed_gather")) return finish("vulkan_embed_windows_test");
    const uint64_t range = dev.desc().caps.max_storage_range_bytes;
    const uint64_t f16_bytes = (uint64_t) kRows * kDimF16 * 2, q8_bytes = (uint64_t) kRows * kDimQ8 / 32 * 34;
    std::printf("range %llu; f16 table %llu bytes, Q8_0 table %llu bytes\n", (unsigned long long) range, (unsigned long long) f16_bytes, (unsigned long long) q8_bytes);
    if (range > f16_bytes || range > q8_bytes) { std::printf("SKIP: this device's binding range holds the tables whole\n"); return kSkipExit; }
    const uint64_t f16_rows_per_window = (range - 256) / ((uint64_t) kDimF16 * 2), q8_rows_per_window = (range - 256) / ((uint64_t) kDimQ8 / 32 * 34);
    auto ids_for = [&](uint64_t window_rows) {
        std::vector<int32_t> ids = {0, 1, (int32_t) window_rows - 1, (int32_t) window_rows, (int32_t) window_rows + 1, (int32_t) (2 * window_rows - 1),
                                    (int32_t) (2 * window_rows), kRows - 1, kRows - 2, 12345, 12345, -1, kRows, kRows + 7};
        return ids;
    };
    const uint64_t before = dev.split_dispatches();
    {   // f16
        std::vector<uint16_t> halves((size_t) kRows * kDimF16);
        for (int r = 0; r < kRows; ++r)
            for (int c = 0; c < kDimF16; ++c) halves[(size_t) r * kDimF16 + c] = to_half((float) (((r * 131 + c * 17) % 255) - 127) / 127.0f);
        Span table = upload_table(dev, halves.data(), halves.size() * 2, halves.size(), Dtype::F16, "f16");
        const std::vector<int32_t> ids = ids_for(f16_rows_per_window);
        Span sids, out;
        const Outcome o = gather_ids(dev, table, ids, kDimF16, sids, out);
        CHECK_MSG(o.ok, "embed_gather f16 over %d rows: %s", kRows, o.why.c_str());
        if (o.ok) {
            const std::vector<float> got = download_floats(dev, out);
            size_t bad = 0;
            for (size_t i = 0; i < ids.size(); ++i)
                for (int c = 0; c < kDimF16; ++c) {
                    const float want = (ids[i] < 0 || ids[i] >= kRows) ? 0.0f : f16_value(ids[i], c);
                    bad += got[i * kDimF16 + c] != want;
                }
            CHECK_MSG(bad == 0, "embed_gather f16: %zu wrong", bad);
            std::printf("embed_gather f16 over %d rows x %d (%.0f MiB), %zu ids around the window edge at row %llu: %zu wrong\n", kRows, kDimF16,
                        (double) f16_bytes / (1 << 20), ids.size(), (unsigned long long) f16_rows_per_window, bad);
        }
        dev.free(table.buf); dev.free(sids.buf); dev.free(out.buf);
    }
    CHECK_MSG(dev.split_dispatches() > before, "the f16 gather was not bound in windows");
    {   // Q8_0: quantised a chunk of rows at a time, so the host never holds the table twice
        std::vector<uint8_t> bytes;
        bytes.reserve(q8_bytes);
        constexpr int kChunk = 2048;
        for (int r0 = 0; r0 < kRows; r0 += kChunk) {
            std::vector<float> chunk((size_t) kChunk * kDimQ8);
            for (int r = 0; r < kChunk; ++r)
                for (int c = 0; c < kDimQ8; ++c) chunk[(size_t) r * kDimQ8 + c] = q8_input(r0 + r, c);
            const Q8Rows q = quantize_q8_0(chunk, kChunk, kDimQ8);
            bytes.insert(bytes.end(), q.bytes.begin(), q.bytes.end());
        }
        Span table = upload_table(dev, bytes.data(), bytes.size(), (uint64_t) kRows * kDimQ8, Dtype::Q8_0, "Q8_0");
        const std::vector<int32_t> ids = ids_for(q8_rows_per_window);
        Span sids, out;
        const uint64_t mid = dev.split_dispatches();
        const Outcome o = gather_ids(dev, table, ids, kDimQ8, sids, out);
        CHECK_MSG(o.ok, "embed_gather q8_0 over %d rows: %s", kRows, o.why.c_str());
        if (o.ok) {
            const std::vector<float> got = download_floats(dev, out);
            size_t bad = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                std::vector<float> want(kDimQ8, 0.0f);
                if (ids[i] >= 0 && ids[i] < kRows) {   // the row alone, quantised the same way
                    std::vector<float> row(kDimQ8);
                    for (int c = 0; c < kDimQ8; ++c) row[c] = q8_input(ids[i], c);
                    want = quantize_q8_0(row, 1, kDimQ8).dequant;
                }
                for (int c = 0; c < kDimQ8; ++c) bad += got[i * kDimQ8 + c] != want[c];
            }
            CHECK_MSG(bad == 0, "embed_gather q8_0: %zu wrong", bad);
            CHECK_MSG(dev.split_dispatches() > mid, "the Q8_0 gather was not bound in windows");
            std::printf("embed_gather q8_0 over %d rows x %d (%.0f MiB), %zu ids around the window edge at row %llu: %zu wrong\n", kRows, kDimQ8,
                        (double) q8_bytes / (1 << 20), ids.size(), (unsigned long long) q8_rows_per_window, bad);
        }
        dev.free(table.buf); dev.free(sids.buf); dev.free(out.buf);
    }
    return finish("vulkan_embed_windows_test");
}
