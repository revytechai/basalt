// tests/backend/vulkan_matmul_mixed_test.cpp - matmul with f32 activations against f16 weights, in either operand order:
// A f32 with B f16 (activations by weights, C = A * W^T) and A f16 with B f32 (weights by activations). The reference
// multiplies the half-rounded values in double; the error is measured against the sum of the absolute products.
#include "vulkan_test.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kMixedRelTol = 1e-5;
struct Shape { int M, N, K; };
static constexpr Shape kShapes[] = {{5, 70, 33}, {16, 64, 256}, {1, 129, 7}, {64, 64, 64}};

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    for (bool a_half : {false, true}) {
        for (const Shape& s : kShapes) {
            char label[96];
            std::snprintf(label, sizeof label, "matmul A %s B %s M=%d N=%d K=%d", a_half ? "f16" : "f32", a_half ? "f32" : "f16", s.M, s.N, s.K);
            std::vector<float> a = random_floats((size_t) s.M * s.K, -1.0f, 1.0f, 11 + s.K);
            std::vector<float> b = random_floats((size_t) s.N * s.K, -1.0f, 1.0f, 12 + s.N);
            bool ok = true, ok2 = true, ok3 = true;
            Span sa = a_half ? upload_halves(dev, a, &ok) : upload_floats(dev, a, &ok);
            Span sb = a_half ? upload_floats(dev, b, &ok2) : upload_halves(dev, b, &ok2);
            Span sc = upload_floats(dev, std::vector<float>((size_t) s.M * s.N, 0.0f), &ok3);
            CHECK(ok && ok2 && ok3);
            const Outcome o = dev.ops().matmul(dev, dev.queue(), MatmulArgs{.a = sa, .b = sb, .c = sc, .M = s.M, .N = s.N, .K = s.K, .acc = Dtype::F32});
            CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
            if (!o.ok) continue;
            const std::vector<float> got = download_floats(dev, sc);
            double worst = 0;
            for (int m = 0; m < s.M; ++m)
                for (int n = 0; n < s.N; ++n) {
                    double ref = 0, mag = 0;
                    for (int k = 0; k < s.K; ++k) {
                        const double p = (double) a[(size_t) m * s.K + k] * b[(size_t) n * s.K + k];
                        ref += p;
                        mag += std::fabs(p);
                    }
                    worst = std::max(worst, std::fabs(got[(size_t) m * s.N + n] - ref) / std::max(mag, 1e-30));
                }
            CHECK_MSG(worst <= kMixedRelTol, "%s: max rel %.3g > %.3g", label, worst, kMixedRelTol);
            std::printf("%s: max rel %.3g (tolerance %.3g)\n", label, worst, kMixedRelTol);
            for (Span* x : {&sa, &sb, &sc}) dev.free(x->buf);
        }
    }
    return finish("vulkan_matmul_mixed_test");
}
