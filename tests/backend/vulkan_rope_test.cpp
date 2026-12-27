// tests/backend/vulkan_rope_test.cpp - the rotary embedding op against a host reference in double, over the host-built angle
// tables of none, linear and YaRN scaling, NEOX (i, i + n_rot/2) and interleaved (2i, 2i + 1) pairing, full and partial rotation
// (the dims past n_rot must come back bit-identical). The op is f32 and in place; no shader computes an angle.
#include "vulkan_test.hpp"

#include "basalt/backend/rope_table.hpp"

#include <algorithm>
#include <cmath>

using namespace vkt;

static constexpr double kRopeAbsTol = 2e-6;     // inputs within +-1, a magnitude correction of about 1.07
static constexpr int kTablePositions = 512;
static constexpr int kRows = 5, kHeads = 3;
static constexpr int kPositions[kRows] = {0, 1, 7, 100, 511};
struct Case { int head_dim, n_rot; bool neox; };
static constexpr Case kCases[] = {{64, 64, true}, {64, 32, true}, {128, 64, false}, {256, 128, true}, {128, 128, false}};

int main() {
    Env e;
    open_or_skip(e);
    VulkanDevice& dev = *e.dev;
    if (!op_present(dev, dev.ops().rope != nullptr, "rope")) return finish("vulkan_rope_test");
    basalt::kernels::RopeScaling none, linear, yarn;
    none.freq_base = linear.freq_base = yarn.freq_base = 10000.0;
    linear.type = basalt::kernels::RopeScalingType::Linear;
    linear.factor = 4.0;
    yarn.type = basalt::kernels::RopeScalingType::YaRN;
    yarn.factor = 4.0;
    yarn.orig_ctx = 4096;
    yarn.ext_factor = 1.0;
    const struct { const char* name; const basalt::kernels::RopeScaling* sc; } scalings[] = {{"none", &none}, {"linear", &linear}, {"yarn", &yarn}};
    const std::vector<int32_t> positions(kPositions, kPositions + kRows);
    for (const auto& sc : scalings)
        for (const Case& c : kCases) {
            const std::vector<float> table = basalt::backend::build_rope_table(*sc.sc, c.n_rot, kTablePositions);
            std::vector<float> x = random_floats((size_t) kRows * kHeads * c.head_dim, -1.0f, 1.0f, 33 + c.head_dim);
            const std::vector<float> original = x;
            bool ok = true, ok2 = true, ok3 = true;
            Span sx = upload_floats(dev, x, &ok), st = upload_floats(dev, table, &ok2), sp = upload_ints(dev, positions, &ok3);
            CHECK(ok && ok2 && ok3);
            const Outcome o = dev.ops().rope(dev, dev.queue(), {.x = sx, .table = st, .positions = sp, .rows = kRows, .n_heads = kHeads, .head_dim = c.head_dim, .n_rot = c.n_rot, .neox = c.neox});
            char label[96];
            std::snprintf(label, sizeof label, "rope %s head_dim=%d n_rot=%d %s", sc.name, c.head_dim, c.n_rot, c.neox ? "neox" : "interleaved");
            CHECK_MSG(o.ok, "%s: %s", label, o.why.c_str());
            if (!o.ok) continue;
            const std::vector<float> got = download_floats(dev, sx);
            const int half = c.n_rot / 2;
            double worst = 0;
            size_t untouched_bad = 0;
            for (int r = 0; r < kRows; ++r)
                for (int h = 0; h < kHeads; ++h) {
                    const size_t base = ((size_t) r * kHeads + h) * c.head_dim;
                    const float* tr = &table[(size_t) positions[r] * c.n_rot];
                    for (int i = 0; i < half; ++i) {
                        const int ia = c.neox ? i : 2 * i, ib = c.neox ? i + half : 2 * i + 1;
                        const double a = original[base + ia], b = original[base + ib], cs = tr[i], sn = tr[half + i];
                        worst = std::max(worst, std::fabs(got[base + ia] - (a * cs - b * sn)));
                        worst = std::max(worst, std::fabs(got[base + ib] - (a * sn + b * cs)));
                    }
                    for (int d = c.n_rot; d < c.head_dim; ++d) untouched_bad += std::memcmp(&got[base + d], &original[base + d], 4) != 0;
                }
            CHECK_MSG(worst <= kRopeAbsTol, "%s: max abs %.3g > %.3g", label, worst, kRopeAbsTol);
            CHECK_MSG(untouched_bad == 0, "%s: %zu dims past n_rot changed", label, untouched_bad);
            std::printf("%s: max abs %.3g (tolerance %.3g)\n", label, worst, kRopeAbsTol);
            for (Span* s : {&sx, &st, &sp}) dev.free(s->buf);
        }
    return finish("vulkan_rope_test");
}
