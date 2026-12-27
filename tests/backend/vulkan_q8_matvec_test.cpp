// tests/backend/vulkan_q8_matvec_test.cpp - matvec over Q8_0 rows (the repo's block_q8_0 layout) against a host reference in
// double, on both paths: the plain one (the weights dequantised in the shader, x in f32) and, where the device has
// VK_KHR_shader_integer_dot_product, the integer-dot one (x quantised to Q8_0 blocks first, the products summed as packed
// int8 dots). The plain path is held to f32 accumulation error; the dot path to a reference that quantises x the same way, and
// to a looser bound against the unquantised x (the cost of quantising the activations).
#include "vulkan_q8.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kQ8PlainRelTol = 1e-5;     // against sum |w x|: f32 accumulation only
static constexpr double kQ8DotRelTol = 1e-4;       // against the reference that quantises x as the shader does
static constexpr double kQ8ActQuantRelTol = 1e-2;  // dot path against the unquantised x: the activations' own rounding
struct Shape { int rows, K; };
static constexpr Shape kShapes[] = {{512, 4096}, {1000, 320}, {37, 32}, {4096, 4096}, {32000, 4096}};   // the last is above one binding

/// x quantised to Q8_0 as the dot path does: d = amax/127 in f32, q = round-half-even(x / d); returns d * q per element
static std::vector<float> quantised_x(const std::vector<float>& x, std::vector<float>& scales, std::vector<int>& qs) {
    std::vector<float> out(x.size());
    scales.assign(x.size() / 32, 0);
    qs.assign(x.size(), 0);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        scales[b] = d;
        for (int j = 0; j < 32; ++j) { qs[b * 32 + j] = (int) std::nearbyint(x[b * 32 + j] * id); out[b * 32 + j] = d * (float) qs[b * 32 + j]; }
    }
    return out;
}

static void run_path(VulkanDevice& dev, bool dot, const char* name) {
    for (const Shape& s : kShapes) {
        std::vector<float> w = random_floats((size_t) s.rows * s.K, -1.0f, 1.0f, 7 + s.K), x = random_floats(s.K, -1.0f, 1.0f, 8);
        const Q8Rows q = quantize_q8_0(w, s.rows, s.K);
        bool ok = true, ok2 = true, ok3 = true;
        Span sw = upload_q8(dev, q, &ok), sx = upload_floats(dev, x, &ok2), sy = upload_floats(dev, std::vector<float>(s.rows, 0.0f), &ok3);
        char label[96];
        std::snprintf(label, sizeof label, "matvec_q8_0 %s rows=%d K=%d", name, s.rows, s.K);
        CHECK_MSG(ok && ok2 && ok3, "%s: upload", label);
        if (!(ok && ok2 && ok3)) continue;
        const uint64_t splits_before = dev.split_dispatches();
        const Outcome o = dev.ops().matvec_q8_0(dev, dev.queue(), sw, sx, sy, s.rows, s.K);
        CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
        if (!o.ok) continue;
        // weights above one binding are bound as windows: the op dispatches more than once
        if (q.bytes.size() > dev.desc().caps.max_storage_range_bytes) CHECK_MSG(dev.split_dispatches() > splits_before, "%s: not bound in windows", label);
        const std::vector<float> got = download_floats(dev, sy);
        std::vector<float> scales;
        std::vector<int> xq;
        const std::vector<float> xd = quantised_x(x, scales, xq);
        double worst = 0, worst_unq = 0;
        for (int r = 0; r < s.rows; ++r) {
            double ref = 0, mag = 0, ref_unq = 0, mag_unq = 0;
            for (int k = 0; k < s.K; ++k) {
                const double wk = q.dequant[(size_t) r * s.K + k];
                if (dot) { ref += wk * xd[k]; mag += std::fabs(wk * xd[k]); }
                ref_unq += wk * x[k];
                mag_unq += std::fabs(wk * x[k]);
            }
            if (!dot) { ref = ref_unq; mag = mag_unq; }
            worst = std::max(worst, std::fabs(got[r] - ref) / std::max(mag, 1e-30));
            worst_unq = std::max(worst_unq, std::fabs(got[r] - ref_unq) / std::max(mag_unq, 1e-30));
        }
        const double tol = dot ? kQ8DotRelTol : kQ8PlainRelTol;
        CHECK_MSG(worst <= tol, "%s: max rel %.3g > %.3g", label, worst, tol);
        if (dot) CHECK_MSG(worst_unq <= kQ8ActQuantRelTol, "%s: against the unquantised x %.3g > %.3g", label, worst_unq, kQ8ActQuantRelTol);
        std::printf("%s: max rel %.3g (tolerance %.3g); against unquantised x %.3g\n", label, worst, tol, worst_unq);
        for (Span* t : {&sw, &sx, &sy}) dev.free(t->buf);
    }
}

int main(int argc, char** argv) {
    const bool dot_only = argc > 1 && std::string(argv[1]) == "dot";   // `dot`: the integer-dot path alone, a skip where there is none
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (!op_present(dev, dev.ops().matvec_q8_0 != nullptr, "matvec_q8_0")) return finish("vulkan_q8_matvec_test");
    std::printf("device integer dot product: %s%s\n", dev.has_int8_dot() ? "yes" : "no",
                dev.has_int8_dot_hardware() && !dev.has_int8_dot_usable() ? " (hardware only: this build made no integer-dot shader)" : "");
    // lavapipe reports it, and a build whose glslc made the shader takes the path; one that did not says so in the caps
    if (dev.desc().name.find("llvmpipe") != std::string::npos) {
        CHECK(dev.has_int8_dot_hardware());
        CHECK(dev.has_int8_dot() == int_dot_shader_built());
        CHECK(dev.desc().caps.int8_dot_note.empty() == int_dot_shader_built());
    }
    // a build without the shader says so in the caps, naming the compiler and the extension it lacks
    if (dev.has_int8_dot_hardware() && !int_dot_shader_built())
        CHECK(has(dev.desc().caps.int8_dot_note, "glslc lacks GL_EXT_integer_dot_product"));
    if (dot_only) {   // never a quiet pass: without the shader or the hardware this is a skip with the reason
        if (!dev.has_int8_dot_usable()) skip_without_int_dot(dev);
        dev.set_int8_dot_for_test(true);
        CHECK(dev.has_int8_dot());
        run_path(dev, true, "integer-dot");
        return finish("vulkan_q8_matvec_dot_test");
    }
    dev.set_int8_dot_for_test(false);
    run_path(dev, false, "plain");
    // a K that is not a multiple of 32 is refused with the reason
    {
        bool ok = true;
        Span w = upload_floats(dev, std::vector<float>(64, 0.0f), &ok), x = w, y = w;
        w.dtype = Dtype::Q8_0;
        const Outcome o = dev.ops().matvec_q8_0(dev, dev.queue(), w, x, y, 2, 33);
        CHECK(!o.ok && has(o.why, "32"));
        dev.free(x.buf);
    }
    return finish("vulkan_q8_matvec_test");
}
