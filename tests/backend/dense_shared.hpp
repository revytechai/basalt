// tests/backend/dense_shared.hpp - what the dense Vulkan tests share: a raw byte buffer on the device, as the weights a form reads.
#pragma once

#include "vulkan_test.hpp"

namespace vkt {

/// A raw byte buffer on the device: the span holds the bytes as they are, of the dtype the form reads them as.
inline Span upload_raw(Device& d, const std::vector<uint8_t>& v, Dtype t, uint64_t count) {
    Buffer b;
    CHECK(d.alloc((v.size() + 3) / 4 * 4, false, b).ok && d.upload(b, 0, v.data(), v.size(), d.queue()).ok);
    Span s;
    s.buf = b;
    s.count = count;
    s.dtype = t;
    return s;
}

}  // namespace vkt
