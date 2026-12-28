// tests/backend/vulkan_record_test.cpp - command-buffer recording, the analogue of a CUDA graph: ops called between record_begin and
// record_end are written into one command buffer with the barriers between them and run nothing; replay submits it, once,
// and again on the buffers' CURRENT contents. A recording holds the buffers, not the values they had.
#include "vulkan_test.hpp"

using namespace vkt;

static constexpr int kCount = 4099;   // odd, past one workgroup
static constexpr float kFactor = 3.0f;

/// (a * kFactor + z) * w, with the same single roundings the shaders make. The multiply is materialized in a volatile temporary, so the compiler cannot contract it with the
/// add into one fma: the shaders cannot either (the scale, the add and the mul are three dispatches, each with its own rounding). The oracle does not rely on a global
/// compiler flag for that.
static std::vector<float> expected(const std::vector<float>& a, const std::vector<float>& z, const std::vector<float>& w) {
    std::vector<float> r(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        volatile float t = a[i] * kFactor;   // the multiply's own rounding, kept
        const float u = t + z[i];
        r[i] = u * w[i];
    }
    return r;
}

/// The oracle rounds the multiply before the add: 0.1f * 3 - 0.3f is zero, and the fused form (one rounding) is -7.45e-09.
static void check_oracle_rounds_separately() {
    const std::vector<float> got = expected({0.1f}, {-0.3f}, {1.0f});
    const float fused = std::fma(0.1f, kFactor, -0.3f);
    CHECK_MSG(got.size() == 1 && got[0] == 0.0f, "the oracle's rounding: 0.1f * 3 + (-0.3f) is %g, not zero (the fused form is %g)", got[0], fused);
    std::printf("the oracle: 0.1f * 3 + (-0.3f) = %g (the fused form would be %g)\n", got[0], fused);
}

static bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    Queue& q = dev.queue();
    CHECK_MSG(dev.can_record(), "the device does not record");
    if (!dev.can_record()) return finish("vulkan_record_test");
    check_oracle_rounds_separately();
    std::vector<float> a = random_floats(kCount, -2.0f, 2.0f, 1), z = random_floats(kCount, -2.0f, 2.0f, 2), w = random_floats(kCount, 0.5f, 1.5f, 3);
    bool ok = true;
    Span sa = upload_floats(dev, a, &ok), sz = upload_floats(dev, z, &ok), sw = upload_floats(dev, w, &ok);
    CHECK(ok);

    // 1. record: three ops, nothing runs and nothing is submitted
    const uint64_t before = dev.submit_count();
    Outcome o = dev.record_begin(q);
    CHECK_MSG(o.ok, "record_begin: %s", o.why.c_str());
    CHECK(dev.ops().scale(dev, q, sa, kFactor).ok);
    CHECK(dev.ops().add(dev, q, sa, sz).ok);
    CHECK(dev.ops().mul(dev, q, sa, sw).ok);
    // what a recording cannot do: copies and waits are not part of it
    CHECK_MSG(!dev.sync().ok && has(dev.sync().why, "record"), "sync while recording");
    CHECK_MSG(!dev.upload(sa.buf, 0, a.data(), 16, q).ok, "upload while recording");
    std::unique_ptr<Recording> rec;
    o = dev.record_end(q, rec);
    CHECK_MSG(o.ok && rec != nullptr, "record_end: %s", o.why.c_str());
    CHECK_MSG(dev.submit_count() == before, "recording submitted %llu times", (unsigned long long) (dev.submit_count() - before));
    CHECK(same(download_floats(dev, sa), a));   // nothing ran
    if (!rec) return finish("vulkan_record_test");

    // 2. replay: one submit, the ops' answer on the contents of the buffers
    uint64_t at = dev.submit_count();
    CHECK_MSG((o = dev.replay(q, *rec)).ok, "replay: %s", o.why.c_str());
    CHECK_MSG(dev.submit_count() - at == 1, "a replay took %llu submits", (unsigned long long) (dev.submit_count() - at));
    CHECK((o = dev.sync()).ok);
    CHECK(same(download_floats(dev, sa), expected(a, z, w)));

    // 3. the buffers' contents change: the replay gives the NEW answer. A recording that captured the values would give the old one
    std::vector<float> a2 = random_floats(kCount, -4.0f, 4.0f, 11), z2 = random_floats(kCount, -1.0f, 1.0f, 12), w2 = random_floats(kCount, 0.1f, 0.9f, 13);
    CHECK(dev.upload(sa.buf, 0, a2.data(), kCount * 4, q).ok && dev.upload(sz.buf, 0, z2.data(), kCount * 4, q).ok && dev.upload(sw.buf, 0, w2.data(), kCount * 4, q).ok);
    at = dev.submit_count();
    CHECK((o = dev.replay(q, *rec)).ok);
    const uint64_t replayed = dev.submit_count() - at;
    CHECK(dev.sync().ok);
    const std::vector<float> got = download_floats(dev, sa);
    CHECK_MSG(same(got, expected(a2, z2, w2)), "the replay did not run on the new contents");
    CHECK_MSG(!same(got, expected(a, z, w)), "the replay returned the first answer");
    std::printf("recorded 3 ops; replayed twice on different contents; submits per replay: %llu\n", (unsigned long long) replayed);

    // 4. replays back to back (the second waits for the first), and the per-op path beside the recording
    for (int i = 0; i < 3; ++i) CHECK((o = dev.replay(q, *rec)).ok);
    CHECK(dev.sync().ok);
    CHECK(dev.ops().scale(dev, q, sz, 2.0f).ok);   // the OpTable path is still usable
    CHECK(dev.sync().ok);
    rec.reset();   // a recording is freed with its buffers' owner still alive
    CHECK(dev.sync().ok);
    for (Span* s : {&sa, &sz, &sw}) dev.free(s->buf);
    return finish("vulkan_record_test");
}
