// tests/backend/moe_experts_device.hpp - the device side of the coded NVFP4 experts: the rig the two tests that run them share.
//
// The checks themselves are in moe_experts_checks.hpp (what the experts must do, on any runner). This file is the runner's device side: the buffers of a layer, the
// banks of its blobs, the plain and the coded path over them, and the coding pass. The two tests (the grouped experts and the one-token kernel) run the same rig on
// the same layer, so the rig lives here and each test adds only what is its own: the kernels it asks the device for.
//
// The rig: a device, and the two paths over a layer. Plain is the grouped kernels without the coding pass, Coded the coded ones.
#pragma once

#include "moe_experts_checks.hpp"
#include "vulkan_test.hpp"

#include <string>
#include <vector>

namespace moe_experts_device {

namespace mx = moe_experts_check;

using namespace vkt;   // the device, the spans and the check macros

/// Which path a layer runs: the plain grouped kernels or the coded ones.
enum class Path { Plain, Coded };

/// The rig: a device, the buffers of a layer, and the two paths over it.
struct Rig : mx::Runner {
    VulkanDevice& dev;
    explicit Rig(VulkanDevice& d) : dev(d) {}

    /// The most pairs of a group the coded kernel takes.
    int widest() const override { return dev.coded_group_max(); }

    /// A buffer of `elements` values, filled with NaN.
    Span scratch(size_t elements, Dtype type) {
        Span s = upload_floats(dev, std::vector<float>(type == Dtype::F16 ? (elements + 1) / 2 : elements, NAN));
        s.count = elements;
        s.dtype = type;
        return s;
    }

    /// The banks of a layer's blobs and its table, on the device. `own` takes every buffer that has to be freed.
    ExpertBanks banks_of(const mx::Layer& l, const Span& plan, std::vector<Span>& own) {
        ExpertBanks b;
        for (const std::vector<uint8_t>& bytes : *l.banks) {
            Buffer buf;
            CHECK(dev.alloc(bytes.size(), false, buf).ok && dev.upload(buf, 0, bytes.data(), bytes.size(), dev.queue()).ok);
            Span s;
            s.buf = buf;
            s.count = bytes.size();
            s.dtype = Dtype::U8;
            b.banks.push_back(s);
            own.push_back(s);
        }
        b.table = upload_ints(dev, l.table);
        own.push_back(b.table);
        b.n_experts = l.experts();
        b.blob_bytes = l.blob_bytes;
        b.groups = plan;
        b.groups.offset = (uint64_t) l.pairs;
        b.groups.count = 4 * (uint64_t) l.pairs;
        b.n_groups = l.pairs;
        b.group_max = l.group_max;
        return b;
    }

    /// The device's sync: a test can make it fail (the seam of the failure-injection check). A sync that fails is the run's failure: the outputs are not read.
    virtual Outcome synchronize() { return dev.sync(); }

    /// The values of a buffer, and the outcome of the download that fetched them: a failed download is a failure, not a vector of zeros.
    virtual Outcome fetch(const Span& s, std::vector<float>& v) {
        v.assign((size_t) s.count, 0.0f);
        Outcome o = dev.sync();
        if (o.ok) o = dev.download(s.buf, s.offset * sizeof(float), v.data(), (size_t) s.count * sizeof(float), dev.queue());
        return o;
    }

    /// The plain path: the experts' rows without the coding pass.
    Outcome plain(const mx::Layer& l, const ExpertBanks& banks, const Span& ids, const Span& x, const Span& h, const Span& y) {
        const OpTable& t = dev.ops();
        Span xr = scratch(l.x.size(), Dtype::F32), hr = scratch(h.count, Dtype::F32);
        Outcome o = t.quantize_q8_0(dev, dev.queue(), x, Span{}, xr, l.rows, l.n_embd);
        if (o.ok) o = t.moe_gate_up_banked(dev, dev.queue(), MoeGateUpBankedArgs{.fmt = ExpertFormat::Nvfp4, .banks = banks, .ids = ids, .x = xr, .h = h, .pairs = l.pairs, .k = 1, .n_embd = l.n_embd, .n_ff = l.n_ff, .swiglu_limit = l.limit});
        if (o.ok) o = t.quantize_q8_0(dev, dev.queue(), h, Span{}, hr, l.pairs, l.n_ff);
        if (o.ok) o = t.moe_down_banked(dev, dev.queue(), MoeDownBankedArgs{.fmt = ExpertFormat::Nvfp4, .banks = banks, .ids = ids, .h = hr, .y = y, .pairs = l.pairs, .n_embd = l.n_embd, .n_ff = l.n_ff});
        const Outcome synced = synchronize();
        dev.free(xr.buf);
        dev.free(hr.buf);
        if (!o.ok) return o;   // the dispatch's own failure comes first
        return synced;         // a sync that failed is the run's failure, with its reason
    }

    /// The coded path: the coding pass and the coded kernels.
    Outcome coded(const mx::Layer& l, const ExpertBanks& banks, const Span& ids, const Span& x, const Span& h, const Span& y) {
        const size_t P = (size_t) l.pairs, padded = P + (size_t) kMoeCodePadRows, H = (size_t) l.n_embd, F = (size_t) l.n_ff;
        MoeExpertsArgs a{.banks = banks, .ids = ids, .x = x, .h = h, .y = y, .codes_x = scratch(padded * H, Dtype::F16), .scales_x = scratch(P * H / 32, Dtype::F32),
                         .codes_h = scratch(padded * F, Dtype::F16), .scales_h = scratch(P * F / 32, Dtype::F32),
                         .rows = l.rows, .pairs = l.pairs, .n_embd = l.n_embd, .n_ff = l.n_ff, .limit = l.limit};
        const Outcome o = dev.ops().moe_experts(dev, dev.queue(), a);
        const Outcome synced = synchronize();
        for (Span* s : {&a.codes_x, &a.scales_x, &a.codes_h, &a.scales_h}) dev.free(s->buf);
        if (!o.ok) return o;
        return synced;
    }

    /// The layer in one path: every output buffer is filled with NaN before it.
    bool run_path(Path path, const mx::Layer& l, mx::Result& out, std::string& why) {
        std::vector<Span> own;
        const Span plan = upload_ints(dev, l.plan);
        own.push_back(plan);
        const ExpertBanks banks = banks_of(l, plan, own);
        Span ids = plan;
        ids.count = (uint64_t) l.pairs;
        const Span x = upload_floats(dev, l.x), h = scratch((size_t) l.pairs * (size_t) l.n_ff, Dtype::F32), y = scratch((size_t) l.pairs * (size_t) l.n_embd, Dtype::F32);
        own.insert(own.end(), {x, h, y});
        const Outcome o = path == Path::Plain ? plain(l, banks, ids, x, h, y) : coded(l, banks, ids, x, h, y);
        bool ok = o.ok;
        why = o.why;
        if (ok) {   // the outputs are read only when the run itself succeeded
            Outcome d = fetch(h, out.h);
            if (d.ok) d = fetch(y, out.y);
            ok = d.ok;
            if (!ok) why = d.why;
        }
        for (Span& s : own) dev.free(s.buf);
        return ok;
    }

    /// The kernels a form needs before it runs: the device's own choice, the test picked them when it opened the device.
    virtual bool prepare(mx::Form form, std::string& why) {
        (void)form;
        (void)why;
        return true;
    }

    /// The layer in the form the checks ask for.
    bool run(mx::Form form, const mx::Layer& l, mx::Result& out, std::string& why) override {
        if (!prepare(form, why)) return false;
        return run_path(form == mx::Form::Plain ? Path::Plain : Path::Coded, l, out, why);
    }

    /// The engine's rounded f32 values, and the coding pass's codes and block scales as f32.
    bool code(const std::vector<float>& in, int rows, int n, std::vector<float>& rounded, std::vector<float>& codes, std::vector<float>& scales, std::string& why) override {
        MoeCodeArgs a{.x = upload_floats(dev, in), .order = {}, .codes = scratch((size_t) (rows + kMoeCodePadRows) * (size_t) n, Dtype::F16), .scales = scratch(in.size() / 32, Dtype::F32),
                      .rows = rows, .out_rows = rows, .n = n};
        Span r = scratch(in.size(), Dtype::F32);
        Outcome o = dev.ops().quantize_q8_0(dev, dev.queue(), a.x, Span{}, r, rows, n);
        if (o.ok) o = dev.ops().moe_code(dev, dev.queue(), a);
        if (o.ok) {
            rounded = download_floats(dev, r);
            scales = download_floats(dev, a.scales);
            std::vector<uint16_t> half(in.size());
            o = dev.download(a.codes.buf, 0, half.data(), half.size() * 2, dev.queue());
            codes.clear();
            for (const uint16_t v : half) codes.push_back(from_half(v));
        }
        why = o.why;
        for (Span* s : {&a.x, &a.codes, &a.scales, &r}) dev.free(s->buf);
        return o.ok;
    }
};

/// The rig whose sync fails: the run must report that failure, with its reason, and not the dispatch's success.
struct FailingSyncRig : Rig {
    using Rig::Rig;
    Outcome synchronize() override { return {false, "the device was lost (injected)"}; }
};

/// The rig's own failure: a sync that fails after a successful dispatch is the run's failure, with the sync's reason. The plain path needs no fp16 shape.
inline int check_sync_failure(VulkanDevice& dev) {
    const mx::Geometry g{512, 512};
    const mx::Pool pool(g, 24, 11);   // a row takes eight different experts, and a third of them are drawn from
    const mx::Rows rows(g.n_embd, 24, 13);
    mx::Plan p;
    const mx::Layer l = rows.window(pool, 0, 1, false, p);
    FailingSyncRig run(dev);
    mx::Result r;
    std::string why;
    const bool ok = run.run(mx::Form::Plain, l, r, why);
    const bool good = !ok && has(why, "injected");
    std::printf("%s sync: a sync that fails after a successful dispatch: %s\n", good ? "ok  " : "FAIL", good ? why.c_str() : (ok ? "the run reported success, with no reason" : why.c_str()));
    return good ? 0 : 1;
}

/// The device's fp16 experts: 0 when the test goes on, the exit code otherwise (a skip with the reason when the device has no usable fp16
/// cooperative-matrix shape).
inline int open_fp16_experts(VulkanDevice& dev) {
    const bool expected = std::getenv("BASALT_TEST_EXPECT_COOPMAT") != nullptr;
    KernelChoices c;
    c.expert_kernel = ExpertKernel::Fp16;
    std::string said;
    const Outcome o = dev.select_kernels(c, &said);
    if (!o.ok) {   // asked for by name: the refusal says what the device lacks
        std::printf("%s: the fp16 experts: %s\n", expected ? "FAIL" : "SKIP", o.why.c_str());
        return expected ? 1 : kSkipExit;
    }
    std::printf("%s\n", said.c_str());
    CHECK(dev.ops().moe_experts != nullptr && dev.ops().moe_code != nullptr);
    return 0;
}

}  // namespace moe_experts_device
