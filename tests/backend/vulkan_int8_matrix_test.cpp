// tests/backend/vulkan_int8_matrix_test.cpp - KernelChoices::int8_matrix (backend.hpp): the head's whole-number product on int8 cooperative matrices (head_i8_matrix.comp).
//
// The form is EXACT: the sum of a row and a token is an int32, and an int32 sum is the same in any order, so every result is the plain kernel's bit for bit, and the two float products at the end are the plain
// kernel's, in its order. The oracle is the int32 sum on the host with the two products after it (dense_shared.hpp); it never calls the code under test.
//
// The modes: bits (a), windows (b), special (c), faults (d), refusals (e), shapes (which shape is chosen, without a device).
#include "vulkan_test.hpp"

#include "dense_shared.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <iterator>
#include <limits>

using namespace vkt;

namespace {

/// The shape the plan chose and the module it named: what the test runs, and what it checks ran.
struct Shape {
    bool matrix = false;   ///< the plan has the int8 matrix head
    ShaderId shader = ShaderId::Count;
    uint32_t m = 0, n = 0, k = 0;
};

/// The options that run the form, and the least rows it runs for.
KernelChoices int8_choices(bool on, int min_rows = 1) {
    KernelChoices c;
    c.int8_matrix = on;
    c.int8_matrix_min_rows = min_rows;
    return c;
}

/// The head's plane: the int8 codes of the rows and their f32 scales, as the op reads them (the codes [rows][K], then the scales [rows]).
struct Plane {
    int rows = 0, K = 0;
    std::vector<int8_t> codes;    ///< the codes of the rows
    std::vector<float> scales;    ///< the row's scale
    std::vector<uint8_t> bytes;   ///< the codes and the scales, as the op reads them
    Span w;
};

/// A plane of int8 codes and f32 scales: the codes are random bytes (-128 to 127), every seventh row is all 127 (the largest sums) and every eleventh all -128.
Plane make_plane(Device& dev, int rows, int K, uint32_t seed) {
    Plane p;
    p.rows = rows;
    p.K = K;
    std::mt19937 rng(seed);
    p.codes.resize((size_t) rows * K);
    for (int r = 0; r < rows; ++r) {
        const int8_t fill = r % 7 == 0 ? (int8_t) 127 : r % 11 == 0 ? (int8_t) -128 : (int8_t) 0;
        for (int k = 0; k < K; ++k) p.codes[(size_t) r * K + k] = fill == 0 ? (int8_t) (rng() % 256u) : fill;
    }
    p.scales.resize(rows);
    for (int r = 0; r < rows; ++r) p.scales[r] = 0.001f + 0.00001f * (float) (rng() % 900u);
    p.bytes.resize((size_t) rows * K + (size_t) rows * 4);
    std::memcpy(p.bytes.data(), p.codes.data(), p.codes.size());
    std::memcpy(p.bytes.data() + p.codes.size(), p.scales.data(), p.scales.size() * 4);
    p.w = upload_raw(dev, p.bytes, Dtype::U8, p.bytes.size());
    return p;
}

/// The plane's bytes again on the device: a row's bytes are changed in the host's copy, and the device runs those.
void reupload(VulkanDevice& dev, Plane& p) {
    dev.free(p.w.buf);
    p.w = upload_raw(dev, p.bytes, Dtype::U8, p.bytes.size());
}

/// The activation rows of a window: the values the head rounds to int8 (w8a8_quantize.comp).
std::vector<float> make_activations(int tokens, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> x((size_t) tokens * K);
    for (float& v : x) v = uniform_float(rng, -4.0f, 4.0f);
    return x;
}

/// One call of the head: the results, and whether something was written past the last of them.
std::vector<float> run(VulkanDevice& dev, const Plane& p, const std::vector<float>& x, int tokens, const KernelChoices& kernels, bool* tail_intact = nullptr) {
    const auto head = [&](const Span& activations, const Span& results) { return dev.ops().head_i8_w8a8(dev, dev.queue(), p.w, activations, results, p.rows, p.K, tokens); };
    return guarded_run(dev, kernels, {p.rows, p.K, tokens}, x, tail_intact, head);
}

/// The shape the plan chose: the module it named and its M, N and K.
Shape plan_shape(VulkanDevice& dev) {
    Shape s;
    const VulkanDevice::KernelPlan& kp = dev.kernel_plan();
    s.matrix = kp.int8_matrix != ShaderId::Count;
    s.shader = kp.int8_matrix;
    s.m = kp.int8_matrix_shape.m;
    s.n = kp.int8_matrix_shape.n;
    s.k = kp.int8_matrix_shape.k;
    return s;
}

/// Whether the form runs this call: the plan has the kernel, the window is big enough, and K is a multiple of the shape's K.
bool form_runs(const Shape& s, int K, int tokens, int min_rows) {
    if (!s.matrix) return false;
    if (tokens < min_rows) return false;
    return s.k != 0 && (uint32_t) K % s.k == 0;
}

// ------------------------------------------------------------------------------------------------------------------ a: the bits

/// The bits of one case: the matrix form's result against the oracle's and against the plain kernel's, and the module that ran.
void bits_case(VulkanDevice& dev, const Shape& s, const Plane& p, int tokens, int min_rows) {
    const std::vector<float> x = make_activations(tokens, p.K, 900u + (uint32_t) tokens);
    const std::vector<float> ref = head_reference(p.codes, p.scales, x, p.rows, p.K, tokens);
    const bool runs = form_runs(s, p.K, tokens, min_rows);
    const uint64_t matrix_before = dev.shader_dispatches(s.shader), plain_before = dev.shader_dispatches(ShaderId::HeadI8);
    bool tail = true;
    const std::vector<float> matrix = run(dev, p, x, tokens, int8_choices(true, min_rows), &tail);
    const uint64_t matrix_after = dev.shader_dispatches(s.shader), plain_after = dev.shader_dispatches(ShaderId::HeadI8);
    const std::vector<float> plain = run(dev, p, x, tokens, int8_choices(false, min_rows));
    CHECK_MSG(tail, "rows=%d K=%d T=%d: something wrote after the last result", p.rows, p.K, tokens);
    size_t apart_oracle = 0, apart_plain = 0;
    for (size_t i = 0; i < matrix.size(); ++i) {
        apart_oracle += std::memcmp(&matrix[i], &ref[i], 4) != 0;
        apart_plain += std::memcmp(&matrix[i], &plain[i], 4) != 0;
    }
    CHECK_MSG(apart_oracle == 0, "rows=%d K=%d T=%d: %zu of %zu results differ from the int32 oracle, bit for bit", p.rows, p.K, tokens, apart_oracle, matrix.size());
    CHECK_MSG(apart_plain == 0, "rows=%d K=%d T=%d: %zu of %zu results differ from the plain kernel's bits", p.rows, p.K, tokens, apart_plain, matrix.size());
    if (runs) {
        CHECK_MSG(matrix_after > matrix_before, "rows=%d K=%d T=%d: the matrix kernel did not run", p.rows, p.K, tokens);
        CHECK_MSG(plain_after == plain_before, "rows=%d K=%d T=%d: the plain head ran as well", p.rows, p.K, tokens);
    } else {
        CHECK_MSG(matrix_after == matrix_before, "rows=%d K=%d T=%d: the matrix kernel ran where it must not", p.rows, p.K, tokens);
        CHECK_MSG(plain_after > plain_before, "rows=%d K=%d T=%d: the plain head did not run", p.rows, p.K, tokens);
    }
    std::printf("BITS rows=%d K=%d T=%d: %zu results, the oracle and the plain kernel bit for bit, the %s kernel ran\n", p.rows, p.K, tokens, matrix.size(), runs ? "matrix" : "plain");
}

/// The bits: over the shapes of the task, against the oracle and beside the plain kernel's.
void mode_bits(VulkanDevice& dev) {
    const Shape s = plan_shape(dev);
    if (!s.matrix) {
        std::printf("BITS: the device has no int8 matrix head; the plain head runs\n");
        return;
    }
    std::printf("BITS: the shape is %ux%ux%u, the plan: %s\n", s.m, s.n, s.k, dev.describe_plan().c_str());
    // the K values of the task: 512, 1024, 2048, and one that is no multiple of the shape's K
    std::vector<int> Ks = {512, 1024, 2048};
    const int odd = s.k > 4 ? (int) (s.k % 4 == 0 ? s.k * 2 + 4 : s.k + 4) : 8;
    Ks.push_back(odd);
    for (const int K : Ks)
        for (const int rows : {1, 64, 100, 2048}) {
            Plane p = make_plane(dev, rows, K, 31u + (uint32_t) (rows * 7 + K));
            for (const int tokens : {1, 31, 32, 33, 128, 300, 512}) bits_case(dev, s, p, tokens, 1);
            dev.free(p.w.buf);
        }
}

// ------------------------------------------------------------------------------------------------------------------ b: the windows and the offsets

/// The weights of the head behind other bytes of their buffer, and the activation and the result at an offset that is not zero: the same bits.
void offsets_case(VulkanDevice& dev, int rows, int K, int tokens) {
    Plane p = make_plane(dev, rows, K, 79u);
    const std::vector<float> x = make_activations(tokens, K, 93u);
    const std::vector<float> ref = head_reference(p.codes, p.scales, x, rows, K, tokens);
    // the weights behind five rows of other bytes, the activation behind eight values, the result after four values and before others
    constexpr int kBefore = 5, kXBefore = 8, kYBefore = 4, kYAfter = 4096;
    constexpr float kMark = -7.0f;
    std::vector<uint8_t> bytes((size_t) kBefore * K, (uint8_t) 0x3F);
    bytes.insert(bytes.end(), p.bytes.begin(), p.bytes.end());
    Plane q = p;
    q.w = upload_raw(dev, bytes, Dtype::U8, bytes.size());
    q.w.offset = (uint64_t) kBefore * K;
    q.w.count -= q.w.offset;
    std::vector<float> xo = x;
    xo.insert(xo.begin(), (size_t) kXBefore, 0.0f);
    Span sx = upload_floats(dev, xo);
    sx.offset += kXBefore;
    sx.count -= kXBefore;
    std::string said;
    CHECK_MSG(dev.select_kernels(int8_choices(true, 1), &said).ok, "select_kernels: %s", said.c_str());
    const Span all = upload_floats(dev, std::vector<float>(kYBefore + ref.size() + kYAfter, kMark));
    Span sy = all;
    sy.offset += kYBefore;
    sy.count = ref.size();
    const Outcome o = dev.ops().head_i8_w8a8(dev, dev.queue(), q.w, sx, sy, rows, K, tokens);
    CHECK_MSG(o.ok, "the offsets: head_i8_w8a8: %s", o.why.c_str());
    const std::vector<float> got = o.ok ? download_floats(dev, sy) : std::vector<float>();
    size_t apart = 0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) apart += std::memcmp(&got[i], &ref[i], 4) != 0;
    CHECK_MSG(apart == 0, "the offsets: %zu of %zu results differ from the oracle", apart, got.size());
    const std::vector<float> around = download_floats(dev, all);   // the device's bytes before and after the results
    const auto marked = [](float v) { return v == kMark; };
    CHECK_MSG(std::all_of(around.begin(), around.begin() + kYBefore, marked) && std::all_of(around.end() - kYAfter, around.end(), marked), "the offsets: something was written outside the results");
    std::printf("OFFSETS rows=%d K=%d T=%d: the weights, the activation and the result at an offset: the oracle's bits\n", rows, K, tokens);
    dev.free(q.w.buf);
    dev.free(sx.buf);
    dev.free(sy.buf);
    dev.free(p.w.buf);
}

/// The weights above one binding's range: they go in windows of whole rows, a dispatch each, and every row lands in its own place.
void windows_case(VulkanDevice& dev, int rows, int K, int tokens) {
    Plane p = make_plane(dev, rows, K, 83u);
    const std::vector<float> x = make_activations(tokens, K, 97u);
    const std::vector<float> ref = head_reference(p.codes, p.scales, x, rows, K, tokens);
    const std::vector<float> whole = run(dev, p, x, tokens, int8_choices(true));
    constexpr uint64_t kRange = 300000;   // bytes: below the weights, above the activation and the results
    const uint64_t range = dev.desc().caps.max_storage_range_bytes, before = dev.split_dispatches();
    dev.limit_storage_range(kRange);
    bool tail = false;
    const std::vector<float> split = run(dev, p, x, tokens, int8_choices(true), &tail);
    dev.limit_storage_range(range);
    CHECK_MSG(dev.split_dispatches() > before, "the windows: the limit did not take");
    CHECK_MSG(!whole.empty() && same_bits(whole, split), "the windows: the weights in windows of their rows give other values than in one");
    CHECK_MSG(tail, "the windows: something was written past the last result");
    size_t apart = 0;
    for (size_t i = 0; i < split.size() && i < ref.size(); ++i) apart += std::memcmp(&split[i], &ref[i], 4) != 0;
    CHECK_MSG(apart == 0, "the windows: %zu of %zu results differ from the oracle", apart, split.size());
    std::printf("WINDOWS rows=%d K=%d T=%d: the weights in %llu windows of their rows: the oracle's bits\n", rows, K, tokens, (unsigned long long) (dev.split_dispatches() - before + 1));
    dev.free(p.w.buf);
}

/// The windows and the offsets.
void mode_windows(VulkanDevice& dev) {
    const Shape s = plan_shape(dev);
    if (!s.matrix) {
        std::printf("WINDOWS: the device has no int8 matrix head; the plain head runs\n");
        return;
    }
    const int K = 512;
    windows_case(dev, 1003, K, 40);
    offsets_case(dev, 100, K, 64);
}

// ------------------------------------------------------------------------------------------------------------------ c: the special rows

/// The special rows of a window: a row of zeros, a row with an infinity and a row with a NaN. The matrix form's result is the plain kernel's, bit for bit.
void special_case(VulkanDevice& dev, int rows, int K, int tokens) {
    Plane p = make_plane(dev, rows, K, 87u);
    std::vector<float> x = make_activations(tokens, K, 101u);
    // a token whose row holds an infinity, and one that holds a NaN
    const int inf_token = tokens > 2 ? tokens - 2 : 0, nan_token = tokens > 1 ? tokens - 1 : 0;
    x[(size_t) inf_token * K + 7] = std::numeric_limits<float>::infinity();
    x[(size_t) nan_token * K + 11] = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> matrix = run(dev, p, x, tokens, int8_choices(true));
    const std::vector<float> plain = run(dev, p, x, tokens, int8_choices(false));
    size_t apart = 0;
    for (size_t i = 0; i < matrix.size(); ++i) apart += std::memcmp(&matrix[i], &plain[i], 4) != 0;
    CHECK_MSG(apart == 0, "the special rows: %zu of %zu results differ from the plain kernel's bits", apart, matrix.size());
    // a row of zeros in the weights: its result is zero
    for (int k = 0; k < K; ++k) p.codes[(size_t) 3 * K + k] = 0;
    std::memcpy(p.bytes.data() + (size_t) 3 * K, p.codes.data() + (size_t) 3 * K, (size_t) K);
    reupload(dev, p);
    const std::vector<float> zero_matrix = run(dev, p, x, tokens, int8_choices(true));
    const std::vector<float> zero_plain = run(dev, p, x, tokens, int8_choices(false));
    size_t zero_apart = 0;
    for (int t = 0; t < tokens; ++t) zero_apart += std::memcmp(&zero_matrix[(size_t) t * rows + 3], &zero_plain[(size_t) t * rows + 3], 4) != 0;
    CHECK_MSG(zero_apart == 0, "the special rows: the row of zeros is not the plain kernel's bits");
    std::printf("SPECIAL rows=%d K=%d T=%d: a row of zeros, a row with an infinity and one with a NaN: the plain kernel's bits\n", rows, K, tokens);
    dev.free(p.w.buf);
}

/// The special rows.
void mode_special(VulkanDevice& dev) {
    if (!plan_shape(dev).matrix) {
        std::printf("SPECIAL: the device has no int8 matrix head; the plain head runs\n");
        return;
    }
    special_case(dev, 64, 512, 33);
}

/// Whether the device lists the unsigned shape of the plan's shape: the codes read as unsigned, with an uint32 accumulator. The faulty module of the unsigned codes needs it.
bool lists_unsigned_shape(const VulkanDevice& dev, uint32_t m, uint32_t n, uint32_t k) {
    for (const VkCooperativeMatrixPropertiesKHR& p : dev.matrix_support().shapes)
        if (p.MSize == m && p.NSize == n && p.KSize == k && p.AType == VK_COMPONENT_TYPE_UINT8_KHR && p.BType == VK_COMPONENT_TYPE_UINT8_KHR && p.CType == VK_COMPONENT_TYPE_UINT32_KHR &&
            p.ResultType == VK_COMPONENT_TYPE_UINT32_KHR && p.scope == VK_SCOPE_SUBGROUP_KHR && p.saturatingAccumulation == VK_FALSE)
            return true;
    return false;
}

/// The faulty module of the plan's shape: the codes read as unsigned (the signed operands left out), and the two float products in the other order.
ShaderId faulty_module(const Shape& s, bool unsigned_codes) {
    if (s.m == 8 && s.n == 8 && s.k == 8) return unsigned_codes ? ShaderId::HeadI8MatrixUnsigned8x8x8 : ShaderId::HeadI8MatrixOrder8x8x8;
    if (s.m == 16 && s.n == 16 && s.k == 32) return unsigned_codes ? ShaderId::HeadI8MatrixUnsigned16x16x32 : ShaderId::HeadI8MatrixOrder16x16x32;
    if (s.m == 16 && s.n == 8 && s.k == 32) return unsigned_codes ? ShaderId::HeadI8MatrixUnsigned16x8x32 : ShaderId::HeadI8MatrixOrder16x8x32;
    return ShaderId::Count;
}

// ------------------------------------------------------------------------------------------------------------------ d: the planted faults

/// The faults: each of them is seen by the bits. The faults in the data are planted in a copy of it and run on the device; the faults in the kernel (the codes read as unsigned, the two products in the other
/// order) are shown by the host's own reading of them, which the bits must tell apart.
void mode_faults(VulkanDevice& dev) {
    const Shape s = plan_shape(dev);
    if (!s.matrix) {
        std::printf("FAULTS: the device has no int8 matrix head; the plain head runs\n");
        return;
    }
    constexpr int kRows = 64, kK = 512, kTokens = 64;
    Plane p = make_plane(dev, kRows, kK, 91u);
    const std::vector<float> x = make_activations(kTokens, kK, 93u);
    const std::vector<float> ref = head_reference(p.codes, p.scales, x, kRows, kK, kTokens);
    const std::vector<float> plain = run(dev, p, x, kTokens, int8_choices(false));
    const std::vector<float> good = run(dev, p, x, kTokens, int8_choices(true));
    CHECK_MSG(same_bits(good, plain), "the faults: the unplanted case is not the plain kernel's bits");
    // each fault is planted alone: the codes and the scales go back to what they were before the next one
    const std::vector<int8_t> codes0 = p.codes;
    const std::vector<float> scales0 = p.scales;
    const auto restore = [&]() {
        p.codes = codes0;
        p.scales = scales0;
        std::memcpy(p.bytes.data(), p.codes.data(), p.codes.size());
        std::memcpy(p.bytes.data() + p.codes.size(), p.scales.data(), p.scales.size() * 4);
        reupload(dev, p);
    };
    const auto apart = [](const std::vector<float>& a, const std::vector<float>& b) {
        size_t n = 0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
        return n;
    };
    // two rows swapped
    {
        for (int k = 0; k < kK; ++k) std::swap(p.codes[(size_t) 0 * kK + k], p.codes[(size_t) 1 * kK + k]);
        std::memcpy(p.bytes.data(), p.codes.data(), p.codes.size());
        reupload(dev, p);
        const std::vector<float> got = run(dev, p, x, kTokens, int8_choices(true));
        CHECK_MSG(apart(got, plain) > 0, "the fault: two rows swapped are not seen");
        std::printf("FAULT two rows swapped: %zu of %zu results differ\n", apart(got, plain), got.size());
    }
    // a row's scale left out: the scale of the first row is zero, as a coding pass that forgot it would write
    {
        restore();
        const float zero = 0.0f;
        std::memcpy(p.bytes.data() + (size_t) kRows * kK, &zero, 4);
        reupload(dev, p);
        const std::vector<float> got = run(dev, p, x, kTokens, int8_choices(true));
        CHECK_MSG(apart(got, plain) > 0, "the fault: a row's scale left out is not seen");
        std::printf("FAULT a row's scale left out: %zu of %zu results differ\n", apart(got, plain), got.size());
    }
    // the last tile of tokens left out: the activations of the last tile are zero
    {
        restore();
        std::vector<float> cut = x;
        const int tile = (int) s.n;
        for (int t = kTokens - tile; t < kTokens; ++t)
            for (int k = 0; k < kK; ++k) cut[(size_t) t * kK + k] = 0.0f;
        const std::vector<float> got = run(dev, p, cut, kTokens, int8_choices(true));
        CHECK_MSG(apart(got, plain) > 0, "the fault: the last tile of tokens left out is not seen");
        std::printf("FAULT the last tile of tokens left out: %zu of %zu results differ\n", apart(got, plain), got.size());
    }
    // the codes read as unsigned: the faulty module (the signed operands left out) in place of the real one
    {
        restore();
        const ShaderId faulty = faulty_module(s, true);
        CHECK_MSG(faulty != ShaderId::Count, "the fault: no faulty module for the shape %ux%ux%u", s.m, s.n, s.k);
        if (!lists_unsigned_shape(dev, s.m, s.n, s.k)) std::printf("FAULT the codes read as unsigned: left out, the device lists no unsigned matrix shape of %ux%ux%u for the faulty module\n", s.m, s.n, s.k);
        if (faulty != ShaderId::Count && lists_unsigned_shape(dev, s.m, s.n, s.k)) {
            dev.set_shader_substitute(s.shader, faulty);
            const std::vector<float> got = run(dev, p, x, kTokens, int8_choices(true));
            dev.set_shader_substitute(s.shader, ShaderId::Count);
            CHECK_MSG(apart(got, plain) > 0, "the fault: the codes read as unsigned are not seen");
            const std::vector<float> unsigned_codes = head_reference(p.codes, p.scales, x, kRows, kK, kTokens, HeadVariant{.unsigned_codes = true});
            CHECK_MSG(same_bits(got, unsigned_codes), "the fault: the codes read as unsigned give other values than the host's own reading of that fault");
            std::printf("FAULT the codes read as unsigned: %zu of %zu results differ, and they are the host's own reading of that fault\n", apart(got, plain), got.size());
        }
    }
    // the two float products in the other order: the faulty module in place of the real one
    {
        restore();
        const ShaderId faulty = faulty_module(s, false);
        CHECK_MSG(faulty != ShaderId::Count, "the fault: no faulty module for the shape %ux%ux%u", s.m, s.n, s.k);
        if (faulty != ShaderId::Count) {
            dev.set_shader_substitute(s.shader, faulty);
            const std::vector<float> got = run(dev, p, x, kTokens, int8_choices(true));
            dev.set_shader_substitute(s.shader, ShaderId::Count);
            CHECK_MSG(apart(got, plain) > 0, "the fault: the two products in the other order are not seen");
            CHECK_MSG(same_bits(got, head_reference(p.codes, p.scales, x, kRows, kK, kTokens, HeadVariant{.row_scale_first = true})), "the fault: the other order gives other values than the host's own reading of that fault");
            std::printf("FAULT the two products in the other order: %zu of %zu results differ, and they are the host's own reading of that fault\n", apart(got, plain), got.size());
        }
    }
    dev.free(p.w.buf);
}

// ------------------------------------------------------------------------------------------------------------------ e: the refusals

/// A device that lacks what the other kind of matrix kernel needs: without shaderFloat16 the int8 head runs, with the plain kernel's bits (the validation run sees whether its features are on); without 8-bit
/// storage the plain head runs, right too, and the report says why.
void mode_features(VulkanDevice& dev) {
    const MatrixSupport real = dev.matrix_support();
    if (!plan_shape(dev).matrix) {
        std::printf("FEATURES: the device has no int8 matrix head\n");
        std::exit(std::getenv("BASALT_TEST_EXPECT_COOPMAT") != nullptr ? 1 : kSkipExit);   // nothing was tried: that is no pass
    }
    for (const bool storage : {true, false}) {
        MatrixSupport s = real;
        s.float16 = false;
        s.storage8 = storage;
        Env e;
        e.backend->set_matrix_support_for_test(s);
        open_or_skip(e);
        const MatrixFeaturesOn& on = e.dev->matrix_features_on();
        CHECK_MSG(!on.float16 && on.int8 == storage && on.storage8 == storage && on.extension == storage, "8-bit storage %d: the device was made with the extension %d, float16 %d, int8 %d, 8-bit storage %d",
                  (int) storage, (int) on.extension, (int) on.float16, (int) on.int8, (int) on.storage8);
        std::string said;
        CHECK_MSG(e.dev->select_kernels(int8_choices(true), &said).ok, "select_kernels: %s", said.c_str());
        const Shape shape = plan_shape(*e.dev);
        CHECK_MSG(shape.matrix == storage, "without shaderFloat16, 8-bit storage %d: the plan is wrong: %s", (int) storage, said.c_str());
        CHECK_MSG(has(said, "storageBuffer8BitAccess") != storage, "the report names the missing feature where it is there, or does not where it is missing: %s", said.c_str());
        Plane p = make_plane(*e.dev, 64, 512, 21u);
        bits_case(*e.dev, shape, p, 33, 1);
        e.dev->free(p.w.buf);
    }
}

/// The refusals: a device with no int8 matrix shape runs the plain head, and the report says why.
void mode_refusals(VulkanDevice& dev) {
    KernelChoices no_shape;
    no_shape.int8_matrix = true;
    check_no_shape(no_shape, &VulkanDevice::KernelPlan::int8_matrix, "int8_matrix cannot run", "no int8 matrix shape");
    // a module of another shape in the kernel's place: refused before anything runs, for the grid is the plan's shape's
    if (const Shape s = plan_shape(dev); s.matrix) {
        const ShaderId other = s.shader == ShaderId::HeadI8Matrix8x8x8 ? ShaderId::HeadI8Matrix16x8x32 : ShaderId::HeadI8Matrix8x8x8;
        Plane p = make_plane(dev, 64, 512, 61u);
        Span sx = upload_floats(dev, make_activations(64, 512, 62u)), sy = upload_floats(dev, std::vector<float>(64 * 64, -7.0f));
        CHECK(dev.select_kernels(int8_choices(true)).ok);
        dev.set_shader_substitute(s.shader, other);
        const Outcome o = dev.ops().head_i8_w8a8(dev, dev.queue(), p.w, sx, sy, 64, 512, 64);
        dev.set_shader_substitute(s.shader, ShaderId::Count);
        CHECK_MSG(!o.ok && has(o.why, "in this shape"), "the refusal: a module of another shape was taken: %s", o.why.c_str());
        for (Span* z : {&p.w, &sx, &sy}) dev.free(z->buf);
    }
    // a K that is no multiple of the shape's K: the plain head runs, and the bits are the plain kernel's
    {
        const Shape s = plan_shape(dev);
        if (!s.matrix) {
            std::printf("REFUSAL no K a multiple of the shape's: the device has no int8 matrix head\n");
        } else {
            const int odd = (int) (s.k * 2 + 4);   // a multiple of 4, and no multiple of the shape's K
            Plane p = make_plane(dev, 64, odd, 93u);
            const std::vector<float> x = make_activations(64, odd, 95u);
            const std::vector<float> plain = run(dev, p, x, 64, int8_choices(false));
            const uint64_t before = dev.shader_dispatches(s.shader);
            const std::vector<float> matrix = run(dev, p, x, 64, int8_choices(true));
            CHECK_MSG(dev.shader_dispatches(s.shader) == before, "the refusal: the matrix kernel ran with a K of %d", odd);
            CHECK_MSG(same_bits(matrix, plain), "the refusal: a K of %d is not the plain kernel's bits", odd);
            std::printf("REFUSAL a K of %d (the shape's K is %u): the plain head runs, the plain kernel's bits\n", odd, s.k);
            dev.free(p.w.buf);
        }
    }
    // a window of fewer tokens than the form's least: the plain head runs
    {
        const Shape s = plan_shape(dev);
        if (s.matrix) {
            const int K = 512, tokens = 8;
            Plane p = make_plane(dev, 64, K, 97u);
            const std::vector<float> x = make_activations(tokens, K, 99u);
            const uint64_t before = dev.shader_dispatches(s.shader);
            const std::vector<float> matrix = run(dev, p, x, tokens, int8_choices(true, 32));
            CHECK_MSG(dev.shader_dispatches(s.shader) == before, "the refusal: the matrix kernel ran with %d tokens", tokens);
            const std::vector<float> plain = run(dev, p, x, tokens, int8_choices(false, 32));
            CHECK_MSG(same_bits(matrix, plain), "the refusal: a window of %d tokens is not the plain kernel's bits", tokens);
            std::printf("REFUSAL %d tokens (the form's least is 32): the plain head runs, the plain kernel's bits\n", tokens);
            dev.free(p.w.buf);
        }
    }
}

/// The choice of the shape on lists of shapes: no device.
int mode_shapes() {
    const auto shape = [](uint32_t m, uint32_t n, uint32_t k) {
        VkCooperativeMatrixPropertiesKHR p{};
        p.MSize = m; p.NSize = n; p.KSize = k;
        p.AType = p.BType = VK_COMPONENT_TYPE_SINT8_KHR;
        p.CType = p.ResultType = VK_COMPONENT_TYPE_SINT32_KHR;
        p.scope = VK_SCOPE_SUBGROUP_KHR;
        return p;
    };
    const auto has_module = [](const MatrixShape& s) { return s.m <= 16 ? std::string() : std::string("no module"); };
    std::string why;
    const auto pick = [&](const std::vector<VkCooperativeMatrixPropertiesKHR>& shapes, uint32_t subgroup, const std::function<std::string(const MatrixShape&)>& refusal) {
        MatrixSupport s;
        s.extension = s.feature = s.int8 = s.storage8 = s.memory_model = s.maintenance4 = true;
        s.subgroup_min = s.subgroup_max = subgroup;
        s.shapes = shapes;
        MatrixShape out;
        why = choose_int8_matrix_shape(s, refusal, out);
        CHECK(why.empty() == (out.m != 0));
        return std::to_string(out.m) + "x" + std::to_string(out.n) + "x" + std::to_string(out.k);
    };
    CHECK(pick({shape(16, 8, 32), shape(16, 16, 32)}, 32, has_module) == "16x16x32");   // the most products first, in either order of the list
    CHECK(pick({shape(16, 16, 32), shape(16, 8, 32)}, 32, has_module) == "16x16x32");
    CHECK(pick({shape(8, 8, 8), shape(16, 8, 32)}, 32, has_module) == "16x8x32");
    const auto small_memory = [](const MatrixShape& s) { return s.n == 16 ? std::string("too much shared memory") : std::string(); };
    CHECK(pick({shape(16, 16, 32), shape(16, 8, 32)}, 32, small_memory) == "16x8x32");   // the largest is past a limit: the next one
    CHECK(pick({shape(32, 32, 32), shape(8, 8, 8)}, 8, has_module) == "8x8x8");         // the largest has no module
    CHECK(pick({shape(32, 32, 32)}, 32, has_module) == "0x0x0" && has(why, "32 x 32 x 32: no module"));   // the build's lack, and not the device's
    CHECK(pick({}, 32, has_module) == "0x0x0" && has(why, "the device lists no int8 matrix shape"));
    VkCooperativeMatrixPropertiesKHR saturating = shape(16, 16, 32), zero_extended = shape(16, 16, 32);
    saturating.saturatingAccumulation = VK_TRUE;
    zero_extended.AType = VK_COMPONENT_TYPE_UINT8_KHR;
    CHECK(pick({saturating, zero_extended, shape(16, 8, 32)}, 32, has_module) == "16x8x32");
    return finish("vulkan_int8_matrix_test shapes");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "shapes") return mode_shapes();
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    std::printf("device: %s (a CI stand-in when it is lavapipe: correctness, not performance)\n", dev.desc().name.c_str());
    std::string said;
    const Outcome o = dev.select_kernels(int8_choices(true, 1), &said);
    if (!o.ok) {
        std::printf("FAIL: select_kernels: %s\n", said.c_str());
        return 1;
    }
    std::printf("%s\n", said.c_str());
    const std::pair<const char*, void (*)(VulkanDevice&)> modes[] = {{"bits", mode_bits}, {"windows", mode_windows}, {"special", mode_special}, {"faults", mode_faults}, {"refusals", mode_refusals}, {"features", mode_features}};
    const auto it = std::find_if(std::begin(modes), std::end(modes), [&](const auto& m) { return mode == m.first; });
    if (it == std::end(modes)) {
        std::printf("usage: vulkan_int8_matrix_test bits | windows | special | faults | refusals | features | shapes\n");
        return 2;
    }
    it->second(dev);
    return finish("vulkan_int8_matrix_test");
}
