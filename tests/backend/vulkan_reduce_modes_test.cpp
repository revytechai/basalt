// tests/backend/vulkan_reduce_modes_test.cpp - the reducing shaders that the ops and matmul parity tests do not run in every reduction mode (#2909, the AMD and Intel audit).
// A reducing shader sums through reduce.glsl: with subgroup operations (the lane count is the device's: 8 to 32 on Intel, 32 or 64 on AMD, 32 on NVIDIA), through a shared-memory
// tree chosen by a specialization constant, or in the module built with no subgroup operation at all. Run as `vulkan_reduce_modes_test <subgroup|shared|module>`, each of
// matvec_q8_0 (the plain path and the integer-dot path) and add_rms_norm gives the result a double reference gives, within the f32 accumulation bound, in the mode asked for, and
// the pipelines made say that the mode asked for is the path that ran. With vulkan_ops_parity (rms_norm_rows, softmax_rows) and vulkan_matmul_parity (matvec f32 and f16) every
// reducing shader is held to the same reference at every subgroup size the three modes imitate.
#include "vulkan_q8.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kPlainTol = 1e-5, kDotTol = 1e-4, kNormTol = 1e-5;
static constexpr float kEps = 1e-6f;

static void q8(VulkanDevice& dev, bool dot, const char* name) {
    for (const int K : {32, 96, 320, 4096}) {
        const int rows = 37;
        std::vector<float> w = random_floats((size_t) rows * K, -1.0f, 1.0f, 11 + K), x = random_floats(K, -1.0f, 1.0f, 12);
        const Q8Rows q = quantize_q8_0(w, rows, K);
        bool ok = true, ok2 = true, ok3 = true;
        Span sw = upload_q8(dev, q, &ok), sx = upload_floats(dev, x, &ok2), sy = upload_floats(dev, std::vector<float>(rows, 0.0f), &ok3);
        CHECK_MSG(ok && ok2 && ok3, "matvec_q8_0 %s K=%d: upload", name, K);
        if (!(ok && ok2 && ok3)) continue;
        const Outcome o = dev.ops().matvec_q8_0(dev, dev.queue(), sw, sx, sy, rows, K);
        CHECK_MSG(o.ok, "matvec_q8_0 %s K=%d: %s", name, K, o.why.c_str());
        if (!o.ok) continue;
        const std::vector<float> got = download_floats(dev, sy);
        // the reference of the dot path quantises x as the shader does
        std::vector<float> xr = x;
        if (dot)
            for (size_t b = 0; b < x.size() / 32; ++b) {
                float amax = 0;
                for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
                const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                for (int j = 0; j < 32; ++j) xr[b * 32 + j] = d * (float) std::nearbyint(x[b * 32 + j] * id);
            }
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double ref = 0, mag = 0;
            for (int k = 0; k < K; ++k) { ref += (double) q.dequant[(size_t) r * K + k] * xr[k]; mag += std::fabs((double) q.dequant[(size_t) r * K + k] * xr[k]); }
            worst = std::max(worst, std::fabs(got[r] - ref) / std::max(mag, 1e-30));
        }
        const double tol = dot ? kDotTol : kPlainTol;
        CHECK_MSG(worst <= tol, "matvec_q8_0 %s K=%d: max rel %.3g > %.3g", name, K, worst, tol);
        std::printf("matvec_q8_0 %s K=%d: max rel %.3g (tolerance %.3g)\n", name, K, worst, tol);
        for (Span* t : {&sw, &sx, &sy}) dev.free(t->buf);
    }
}

static void add_norm(VulkanDevice& dev) {
    for (const int n : {64, 256, 4096}) {
        const int rows = 5;
        AddNormInputs in(dev, rows, n);
        auto& [x, y, w, sx, sy, sw, sum, out] = in;
        if (!in.run(dev, rows, n, kEps)) continue;
        const std::vector<float> go = download_floats(dev, out);
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int i = 0; i < n; ++i) { const double v = (double) x[(size_t) r * n + i] + y[(size_t) r * n + i]; ss += v * v; }
            const double inv = 1.0 / std::sqrt(ss / n + (double) kEps);
            worst = std::max(worst, add_rms_norm_row_rel(x, y, w, go, r, n, inv));
        }
        CHECK_MSG(worst <= kNormTol, "add_rms_norm n=%d: max rel %.3g > %.3g", n, worst, kNormTol);
        std::printf("add_rms_norm n=%d: max rel %.3g (tolerance %.3g)\n", n, worst, kNormTol);
        for (Span* t : {&sx, &sy, &sw, &sum, &out}) dev.free(t->buf);
    }
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "subgroup";
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    const Capabilities& c = dev.desc().caps;
    announce_and_set_reduce_mode(dev, mode);
    if (!op_present(dev, dev.ops().matvec_q8_0 != nullptr, "matvec_q8_0") || !op_present(dev, dev.ops().add_rms_norm != nullptr, "add_rms_norm")) return finish("vulkan_reduce_modes_test");
    dev.set_int8_dot_for_test(false);
    q8(dev, false, "plain");
    if (dev.has_int8_dot_usable()) {
        dev.set_int8_dot_for_test(true);
        q8(dev, true, "integer-dot");
    } else {
        std::printf("no integer-dot shader on this device or build: the dot path is not run\n");
    }
    add_norm(dev);
    // the mode asked for is the path that ran
    const uint32_t via_subgroup = dev.reduce_pipelines(0), via_constant = dev.reduce_pipelines(1), via_module = dev.reduce_pipelines(2);
    std::printf("reducing pipelines made: subgroup %u, shared by constant %u, shared module %u\n", via_subgroup, via_constant, via_module);
    if (mode == "shared") CHECK(via_constant >= 2 && via_subgroup == 0 && via_module == 0);
    if (mode == "module") CHECK(via_module >= 2 && via_subgroup == 0 && via_constant == 0);
    if (mode == "subgroup" && c.subgroup_size > 0) CHECK(via_subgroup >= 2 || via_module >= 2);
    return finish(("vulkan_reduce_modes_test (" + mode + ")").c_str());
}
