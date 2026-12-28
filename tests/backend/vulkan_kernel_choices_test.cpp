// tests/backend/vulkan_kernel_choices_test.cpp - KernelChoices (backend.hpp): the alternative forms of the NVFP4 experts (4 or 8 weight rows a workgroup, a group of one pair as the per-pair kernel, the
// FP4 value by arithmetic, the activation staged once in shared memory) and of the BF16 matvec (four rows a workgroup), with the reduction tree through subgroup shuffles where the device's subgroups are
// always 32 wide. Every selection must give the plain kernels' output bit for bit, for groups of one pair (a decode token) AND groups of several (a prefill chunk), for row counts that the rows a
// workgroup do not divide, and for several activation rows; nothing may come out NaN; a request that cannot run here must fall back to a form that gives the same bits, and say so; a bad request is refused by name.
#include "vulkan_test.hpp"

#include "microbench_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace vkt;

namespace {

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }
bool any_nan(const std::vector<float>& v) {
    for (float x : v)
        if (std::isnan(x)) return true;
    return false;
}

struct Selection {
    const char* name;
    KernelChoices c;
};

/// One NVFP4 layer's experts (6 blobs of a small shape) and what the grouped ops give for a routing.
struct Experts {
    static constexpr int kN = 256, kFf = 192, kBlobs = 6;
    uint64_t blob_bytes = 0, stride = 0;
    uint64_t gu_row = 0, d_row = 0, up_off = 0, down_off = 0, tail_off = 0;
    Span bank, table;
    Experts(VulkanDevice& dev) {
        gu_row = (uint64_t) kN / 64 * 36;
        d_row = (uint64_t) kFf / 64 * 36;
        up_off = gu_row * kFf;
        down_off = 2 * up_off;
        tail_off = down_off + d_row * kN;
        blob_bytes = tail_off + 16;
        stride = (blob_bytes + 255) / 256 * 256;
        std::vector<uint8_t> bytes((size_t) stride * kBlobs);
        std::mt19937 rng(41);
        for (uint8_t& b : bytes) b = (uint8_t) rng();
        for (int e = 0; e < kBlobs; ++e) {
            const float tail[4] = {0.015625f, 0.0078125f, 0.00390625f, 0.0f};   // finite scales
            std::memcpy(bytes.data() + (size_t) e * stride + tail_off, tail, 16);
        }
        Buffer b;
        CHECK(dev.alloc(bytes.size(), false, b).ok);
        CHECK(dev.upload(b, 0, bytes.data(), bytes.size(), dev.queue()).ok);
        bank.buf = b;
        bank.count = bytes.size();
        bank.dtype = Dtype::U8;
        std::vector<int32_t> tab((size_t) kBlobs * 2);
        for (int e = 0; e < kBlobs; ++e) { tab[(size_t) e * 2] = 0; tab[(size_t) e * 2 + 1] = (int32_t) ((uint64_t) e * stride); }
        table = upload_ints(dev, tab);
    }
    void free(VulkanDevice& dev) { dev.free(bank.buf); dev.free(table.buf); }
};

/// The routings the experts are run with: a decode token, two rows, a chunk and one expert.
struct ExpertRouting {
    const char* what;
    std::vector<int32_t> ids;
    int rows, k;
};

/// Runs gate/up then down for `ids` (pair = row * k + j, `rows` activation rows) with the selection active; returns both outputs.
/// `before`: the activations start that many values into their buffers (a start that is no multiple of 4 has a path of its own in the kernels).
/// The down op runs a second time over an h changed after the gate/up: the two results must differ, for the down op reads what the gate/up wrote.
bool run_experts(VulkanDevice& dev, Experts& ex, const ExpertRouting& r, std::vector<float>& h_out, std::vector<float>& y_out, std::string& why, size_t before = 0) {
    const std::vector<int32_t>& ids = r.ids;
    const int P = (int) ids.size(), rows = r.rows, k = r.k;
    const OpTable& t = dev.ops();
    Span ids_dev = upload_ints(dev, ids);
    Span plan = upload_ints(dev, std::vector<int32_t>((size_t) moe_plan_ints(P), 0));
    MoePlanArgs pa;
    pa.ids = ids_dev; pa.plan = plan; pa.pairs = P; pa.k = k; pa.n_expert = Experts::kBlobs; pa.group_max = 16;
    Outcome o = t.moe_plan(dev, dev.queue(), pa);
    if (!o.ok) { why = o.why; return false; }
    ExpertBanks banks;
    banks.banks.push_back(ex.bank);
    banks.table = ex.table;
    banks.n_experts = Experts::kBlobs;
    banks.blob_bytes = ex.blob_bytes;
    banks.groups = plan;
    banks.groups.offset = (uint64_t) P;
    banks.groups.count = 4 * (uint64_t) P;
    banks.n_groups = P;
    banks.group_max = 16;
    Span sorted = plan;
    sorted.count = (uint64_t) P;
    std::vector<float> values = random_floats((size_t) rows * Experts::kN, -1.0f, 1.0f, 51);
    values.insert(values.begin(), before, 9.0f);
    Span x = upload_floats(dev, values);
    Span h = upload_floats(dev, std::vector<float>(before + (size_t) P * Experts::kFf, -7.0f));
    for (Span* s : {&x, &h}) { s->offset += before; s->count -= before; }
    Span y = upload_floats(dev, std::vector<float>((size_t) P * Experts::kN, -7.0f));
    o = t.moe_gate_up_banked(dev, dev.queue(), MoeGateUpBankedArgs{.fmt = ExpertFormat::Nvfp4, .banks = banks, .ids = sorted, .x = x, .h = h, .pairs = P, .k = 1, .n_embd = Experts::kN, .n_ff = Experts::kFf, .swiglu_limit = 7.0f});
    if (o.ok) o = t.moe_down_banked(dev, dev.queue(), MoeDownBankedArgs{.fmt = ExpertFormat::Nvfp4, .banks = banks, .ids = sorted, .h = h, .y = y, .pairs = P, .n_embd = Experts::kN, .n_ff = Experts::kFf});
    if (!o.ok) { why = o.why; return false; }
    (void) dev.sync();
    h_out = download_floats(dev, h);
    y_out = download_floats(dev, y);
    {
        // the control: the down op reads the gate/up's output. The h is changed after the gate/up, and the down op must give another y.
        std::vector<float> other((size_t) P * Experts::kFf);
        for (size_t i = 0; i < other.size(); ++i) other[i] = 1.5f + 0.25f * (float) (i % 5);
        CHECK(dev.upload(h.buf, before * sizeof(float), other.data(), other.size() * sizeof(float), dev.queue()).ok);
        Span y2 = upload_floats(dev, std::vector<float>((size_t) P * Experts::kN, -7.0f));
        const Outcome o2 = t.moe_down_banked(dev, dev.queue(), MoeDownBankedArgs{.fmt = ExpertFormat::Nvfp4, .banks = banks, .ids = sorted, .h = h, .y = y2, .pairs = P, .n_embd = Experts::kN, .n_ff = Experts::kFf});
        CHECK_MSG(o2.ok, "the control's down: %s", o2.why.c_str());
        std::vector<float> got2;
        if (o2.ok) got2 = download_floats(dev, y2);
        CHECK_MSG(got2.size() == y_out.size() && (got2.empty() || std::memcmp(got2.data(), y_out.data(), got2.size() * 4) != 0),
                  "the down op does not read the gate/up's output: the same y came from another h");
        dev.free(y2.buf);
    }
    for (Span* s : {&ids_dev, &plan, &x, &h, &y}) dev.free(s->buf);
    return true;
}

}  // namespace

/// The selections the test asks for: the experts' rows, the BF16 rows, the attention lanes.
struct KernelSelection {
    const char* name;
    KernelChoices c;
};

/// A bad request is refused by name; the default is the plain kernels.
static void case_bad_request(VulkanDevice& dev) {
    KernelChoices bad;
    bad.expert_rows = 3;
    const Outcome o = dev.select_kernels(bad);
    CHECK(!o.ok && has(o.why, "expert_rows"));
    KernelChoices none;
    std::string said;
    CHECK(dev.select_kernels(none, &said).ok);
    CHECK(dev.kernel_plan().gate_up == ShaderId::Count && dev.kernel_plan().bf16 == ShaderId::Count);
    std::printf("%s\n", said.c_str());
}

/// The selection's experts with the activations 1 and 4 values into their buffers: the bits `h` and `y` of a start at 0.
static void check_starts(VulkanDevice& dev, Experts& ex, const ExpertRouting& r, const char* selection, const std::vector<float>& h, const std::vector<float>& y) {
    for (const size_t before : {(size_t) 1, (size_t) 4}) {
        std::vector<float> h2, y2;
        std::string why;
        CHECK_MSG(run_experts(dev, ex, r, h2, y2, why, before) && same_bits(h, h2) && same_bits(y, y2), "%s experts (%s): other bits with the activations %zu values into their buffers. %s", selection, r.what, before, why.c_str());
    }
}

/// The experts: the plain kernels and every selection give the same bits.
static void case_experts(VulkanDevice& dev, Experts& ex, const std::vector<KernelSelection>& selections, const std::vector<ExpertRouting>& routings) {
    std::vector<std::vector<float>> base_h, base_y;
        KernelChoices none;
        CHECK(dev.select_kernels(none).ok);
        for (const ExpertRouting& r : routings) {
            std::vector<float> h, y;
            std::string why;
            const bool ok = run_experts(dev, ex, r, h, y, why);   // the control runs with it: the down op follows the gate/up
            CHECK_MSG(ok, "plain experts (%s): %s", r.what, why.c_str());
            CHECK_MSG(ok && !any_nan(h) && !any_nan(y), "plain experts (%s): NaN in the output", r.what);
            check_starts(dev, ex, r, "plain", h, y);
            base_h.push_back(h);
            base_y.push_back(y);
        }
    for (const KernelSelection& s : selections) {
        std::string said;
        const Outcome so = dev.select_kernels(s.c, &said);
        CHECK_MSG(so.ok, "%s: %s", s.name, so.why.c_str());
        if (!so.ok) continue;
        std::printf("%s -> %s\n", s.name, said.c_str());
        if (s.c.shuffle_tree && !dev.shuffle_tree_usable()) CHECK_MSG(has(said, "shared-memory tree"), "%s: the fallback is not named: %s", s.name, said.c_str());
        for (size_t i = 0; i < routings.size(); ++i) {
            std::vector<float> h, y;
            std::string why;
            const bool ok = run_experts(dev, ex, routings[i], h, y, why);
            CHECK_MSG(ok, "%s (%s): %s", s.name, routings[i].what, why.c_str());
            if (!ok) continue;
            CHECK_MSG(!any_nan(h) && !any_nan(y), "%s (%s): NaN in the output", s.name, routings[i].what);
            CHECK_MSG(same_bits(h, base_h[i]) && same_bits(y, base_y[i]), "%s (%s): not the plain kernels' bits", s.name, routings[i].what);
            check_starts(dev, ex, routings[i], s.name, h, y);
        }
    }
    ex.free(dev);
}

/// The BF16 matvec: rows that four do not divide, one activation row and several (matvec_tokens), the plain and each selection.
static void case_bf16(VulkanDevice& dev, const std::vector<KernelSelection>& selections) {
    const OpTable& t = dev.ops();
    struct Dense { int rows, K, tokens; };
    const Dense dense[] = {{1, 256, 1}, {3, 256, 1}, {7, 512, 1}, {10, 128, 1}, {33, 64, 1}, {4, 1024, 1}, {5, 256, 3}, {9, 128, 2}, {64, 128, 1}};
    std::vector<std::vector<float>> base_dense;
    for (int pass = 0; pass < 1 + (int) selections.size(); ++pass) {
    std::string said;
    if (pass == 0) { KernelChoices none; CHECK(dev.select_kernels(none).ok); }
    else CHECK(dev.select_kernels(selections[pass - 1].c, &said).ok);
    for (size_t i = 0; i < sizeof dense / sizeof dense[0]; ++i) {
        const Dense& d = dense[i];
        std::vector<float> wf = random_floats((size_t) d.rows * d.K, -1.0f, 1.0f, 60 + (uint32_t) i);
        std::vector<uint16_t> wb(wf.size());
        for (size_t j = 0; j < wf.size(); ++j) { uint32_t u; std::memcpy(&u, &wf[j], 4); wb[j] = (uint16_t) (u >> 16); }   // bf16 by truncation
        Buffer b;
        CHECK(dev.alloc(wb.size() * 2 + 4, false, b).ok);
        CHECK(dev.upload(b, 0, wb.data(), wb.size() * 2, dev.queue()).ok);
        Span w;
        w.buf = b; w.count = wb.size(); w.dtype = Dtype::BF16;
        Span x = upload_floats(dev, random_floats((size_t) d.K * d.tokens, -1.0f, 1.0f, 70 + (uint32_t) i));
        Span y = upload_floats(dev, std::vector<float>((size_t) d.rows * d.tokens, -7.0f));
        const Outcome o = d.tokens == 1 ? t.matvec_bf16(dev, dev.queue(), w, x, y, d.rows, d.K) : t.matvec_tokens(dev, dev.queue(), MatvecTokensArgs{.kind = MatvecKind::Bf16, .w = w, .scales = Span{}, .x = x, .y = y, .rows = d.rows, .K = d.K, .tokens = d.tokens});
        CHECK_MSG(o.ok, "matvec_bf16 rows %d K %d tokens %d: %s", d.rows, d.K, d.tokens, o.why.c_str());
        std::vector<float> out;
        if (o.ok) { (void) dev.sync(); out = download_floats(dev, y); }
        CHECK_MSG(!any_nan(out), "matvec_bf16 rows %d: NaN or an unwritten row in the output", d.rows);
        for (float v : out) CHECK(v != -7.0f);   // every row written (the -7 fill is gone)
        if (pass == 0) base_dense.push_back(out);
        else CHECK_MSG(same_bits(out, base_dense[i]), "%s: matvec_bf16 rows %d K %d tokens %d is not the plain kernel's bits", selections[pass - 1].name, d.rows, d.K, d.tokens);
        for (Span* s : {&w, &x, &y}) dev.free(s->buf);
    }
    }
}

/// The lanes kernel needs workgroups of 512 invocations: below that the fallback runs, and the explanation names it.
static void case_attention_fallback(VulkanDevice& dev) {
    KernelChoices kc;
    kc.attend_lanes = true;
    std::string said;
    CHECK(dev.select_kernels(kc, &said).ok);
    const bool lanes = dev.kernel_plan().attend_lanes;
    CHECK_MSG(lanes != has(said, "the plain attention runs"), "the lane form is %s the plan and the explanation says: %s", lanes ? "in" : "not in", said.c_str());
    dev.limit_workgroup_invocations(256);
    std::string said_min;
    CHECK(dev.select_kernels(kc, &said_min).ok);
    CHECK_MSG(!dev.kernel_plan().attend_lanes, "the lane form is in the plan on a device with 256 invocations a workgroup");
    CHECK_MSG(has(said_min, "the plain attention runs"), "the fallback is not named: %s", said_min.c_str());
    std::printf("attention lanes below 512 invocations: %s\n", said_min.c_str());
    dev.limit_workgroup_invocations(0);
    CHECK(dev.select_kernels(kc, &said).ok);
}

/// Decode attention: the plain partials and the lane-a-(cell, query head) form, merged: the same output bits.
static void case_attention(VulkanDevice& dev, const OpTable& t) {
    if (t.qsa_attend_splitk != nullptr && t.qsa_merge != nullptr) {
    constexpr int kH = 16, kKv = 2, kHd = 256, kPage = 4, kCells = 300, kCap = 299, kChunk = 64;
    const AttendGeometry geom{kH, kKv, kHd, kPage, kCap, kChunk};
    const uint64_t rows = (uint64_t) (kCells / kPage) * kKv * kPage, pool_bytes = rows * kHd * 2;
    std::vector<uint8_t> kb((size_t) pool_bytes), vb((size_t) pool_bytes);
    std::mt19937 rng(77);
    for (size_t i = 0; i < kb.size(); i += 2) { kb[i] = (uint8_t) rng(); kb[i + 1] = (uint8_t) (0x30 + rng() % 12); vb[i] = (uint8_t) rng(); vb[i + 1] = (uint8_t) (0x30 + rng() % 12); }   // f16 of |x| 0.125..1
    auto pool = [&](const std::vector<uint8_t>& bytes) {
        Buffer b;
        CHECK(dev.alloc(bytes.size(), false, b).ok);
        CHECK(dev.upload(b, 0, bytes.data(), bytes.size(), dev.queue()).ok);
        Span s;
        s.buf = b; s.count = rows * kHd; s.dtype = Dtype::F16;
        return s;
    };
    Span k = pool(kb), v = pool(vb);
    std::vector<int32_t> pages((size_t) (kCells / kPage));
    for (size_t i = 0; i < pages.size(); ++i) pages[i] = (int32_t) i;
    Span tab = upload_ints(dev, pages), q = upload_floats(dev, random_floats((size_t) kH * kHd, -1.0f, 1.0f, 78));
    const size_t part_n = (size_t) qsa_attend_scratch_floats(1, kCap, kChunk, kH, kHd) + 4;
    std::vector<std::vector<float>> plain_attend;
    for (int pass = 0; pass < 2; ++pass) {   // 0: plain, 1: attend_lanes asked for
        KernelChoices kc;
        kc.attend_lanes = pass == 1;
        std::string said;
        CHECK(dev.select_kernels(kc, &said).ok);
        const bool lanes = dev.kernel_plan().attend_lanes;
        if (pass == 1) {
            // the lane form is the plan's, or the explanation names the fallback: the selector never keeps the plain shader in silence
            CHECK_MSG(lanes != has(said, "the plain attention runs"), "the lane form is %s the plan and the explanation says: %s", lanes ? "in" : "not in", said.c_str());
            std::printf("attention lanes: %s (the plan's lane form: %s)\n", said.c_str(), lanes ? "yes" : "no, the fallback is named");
        }
        for (const int count : {1, 70, 299}) {
            std::vector<int32_t> sel((size_t) (1 + kCap), 0);
            sel[0] = count;
            for (int j = 0; j < count; ++j) sel[(size_t) (1 + j)] = j;
            Span ss = upload_ints(dev, sel);
            Span part = upload_floats(dev, std::vector<float>(part_n, 0.0f)), out = upload_floats(dev, std::vector<float>((size_t) kH * kHd, -7.0f));
            const QsaAttendArgs a = attend_args(geom, q, k, v, tab, ss, part, out);
            Outcome o = t.qsa_attend_splitk(dev, dev.queue(), a);
            if (o.ok) o = t.qsa_merge(dev, dev.queue(), a);
            CHECK_MSG(o.ok, "attention (%d cells, lanes %d): %s", count, pass, o.why.c_str());
            std::vector<float> got;
            if (o.ok) { (void) dev.sync(); got = download_floats(dev, out); }
            CHECK_MSG(!any_nan(got), "attention (%d cells, lanes %d): NaN in the output", count, pass);
            if (pass == 1 && lanes) {
                // the lane form is in the plan, so it ran: the device's report of what ran names it
                const std::string ran = dev.kernels_ran();
                CHECK_MSG(ran.find("qsa_attend_lanes_f16") != std::string::npos, "the lane form is in the plan but did not run: %s", ran.c_str());
            }
            if (pass == 0) plain_attend.push_back(got);
            else CHECK_MSG(same_bits(got, plain_attend[count == 1 ? 0 : count == 70 ? 1 : 2]), "attention (%d cells): the lanes form is not the plain kernel's bits", count);
            for (Span* s : {&ss, &part, &out}) dev.free(s->buf);
        }
    }
    // the lanes kernel needs workgroups of 512 invocations: below that the fallback runs, and the explanation names it
    case_attention_fallback(dev);
    for (Span* s : {&k, &v, &tab, &q}) dev.free(s->buf);
    }
}

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const OpTable& t = dev.ops();
    if (!op_present(dev, t.moe_gate_up_banked != nullptr && t.moe_down_banked != nullptr && t.moe_plan != nullptr && t.matvec_bf16 != nullptr && t.matvec_tokens != nullptr, "the expert and BF16 ops")) return finish("vulkan_kernel_choices_test");
    std::printf("kernel choices on %s (subgroup size %u, the shuffle tree is %s here)\n", dev.desc().name.c_str(), dev.desc().caps.subgroup_size, dev.shuffle_tree_usable() ? "usable" : "NOT usable: the fallback runs");
    const std::vector<KernelSelection> selections = {
    {"experts 4 rows", {4, false, false}},       {"experts 8 rows", {8, false, false}},      {"experts 4 rows + shuffle tree", {4, false, true}},
    {"experts 8 rows + shuffle tree", {8, false, true}}, {"BF16 4 rows", {0, true, false}},  {"BF16 4 rows + shuffle tree", {0, true, true}},
    {"attention lanes", {0, false, false, true}},
    {"everything on", {8, true, true, true}},
    };
    const std::vector<ExpertRouting> routings = {
    {"a decode token: groups of one pair", {4, 1, 3}, 1, 3},
    {"two rows, distinct experts in each", {0, 2, 5, 1, 3, 4}, 2, 3},
    {"a chunk: groups of several pairs", {2, 2, 2, 5, 5, 0, 0, 3, 3, 3, 3, 1, 4, 4, 2, 5}, 8, 2},
    {"all the pairs one expert (a group of 16)", {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 16, 1},
    };
    Experts ex(dev);
    case_bad_request(dev);
    case_experts(dev, ex, selections, routings);
    case_bf16(dev, selections);
    case_attention(dev, t);
    KernelChoices none;
    (void) dev.select_kernels(none);
    std::printf("kernel choices: %zu selections, 4 routings (groups of 1, several, 16) and 9 BF16 shapes, every output the plain kernels' bits\n", selections.size());
    return finish("vulkan_kernel_choices_test");
}
