// tests/backend/rope_table_test.cpp - the host-built rotary angle table against the engine's scaling contract
// (kernels/rope_scaling.hpp): the table is built in double, the contract's float arithmetic (`rope_scaled_angle`) is the
// reference, and the two agree to kTableVsContractTol over every pair of every position, for none, linear and YaRN.
#include "basalt/backend/rope_table.hpp"

#include <cmath>
#include <cstdio>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECK_MSG(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static constexpr double kTableVsContractTol = 5e-5;   // float32 cosf/sinf of an angle up to a few hundred radians
static constexpr int kNRot = 64, kPositions = 256;

static double worst_against_contract(const kernels::RopeScaling& sc, const std::vector<float>& table, int n_rot) {
    const kernels::RopeKernelArgs a = sc.kernel_args(n_rot);
    double worst = 0;
    for (int pos = 0; pos < kPositions; ++pos)
        for (int i = 0; i < n_rot / 2; ++i) {
            const float inv_freq = std::pow((float) sc.freq_base, -2.0f * (float) i / (float) n_rot);
            float c = 0, s = 0;
            kernels::rope_scaled_angle((float) pos * inv_freq, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, i, c, s);
            worst = std::fmax(worst, std::fabs(table[(size_t) pos * n_rot + i] - c));
            worst = std::fmax(worst, std::fabs(table[(size_t) pos * n_rot + n_rot / 2 + i] - s));
        }
    return worst;
}

int main() {
    kernels::RopeScaling none;
    none.freq_base = 10000.0;
    kernels::RopeScaling linear = none;
    linear.type = kernels::RopeScalingType::Linear;
    linear.factor = 4.0;
    kernels::RopeScaling yarn = none;
    yarn.type = kernels::RopeScalingType::YaRN;
    yarn.factor = 4.0;
    yarn.orig_ctx = 4096;
    yarn.ext_factor = 1.0;
    const struct { const char* name; const kernels::RopeScaling* sc; } cases[] = {{"none", &none}, {"linear", &linear}, {"yarn", &yarn}};
    for (const auto& c : cases) {
        const std::vector<float> table = backend::build_rope_table(*c.sc, kNRot, kPositions);
        CHECK_MSG(table.size() == (size_t) kPositions * kNRot, "%s: %zu values", c.name, table.size());
        if (table.size() != (size_t) kPositions * kNRot) continue;
        const double worst = worst_against_contract(*c.sc, table, kNRot);
        CHECK_MSG(worst <= kTableVsContractTol, "%s: max abs difference from the contract %.3g", c.name, worst);
        std::printf("%s: table of %d positions x %d, max abs difference from rope_scaled_angle %.3g (tolerance %.3g)\n", c.name, kPositions,
                    kNRot, worst, kTableVsContractTol);
        CHECK(table[0] == 1.0f * (float) c.sc->mscale() || c.sc->type == kernels::RopeScalingType::YaRN);   // position 0: cos 1 (times mscale)
        CHECK(table[kNRot / 2] == 0.0f);                                                                   // position 0: sin 0
    }
    // the identity scaling is exactly the unscaled angles, magnitude 1
    const std::vector<float> id = backend::build_rope_table(none, kNRot, 4);
    if (id.size() == (size_t) 4 * kNRot) CHECK(id[1 * kNRot + 0] == (float) std::cos(1.0) && id[1 * kNRot + kNRot / 2] == (float) std::sin(1.0));
    else CHECK(false);
    if (g_fail == 0) std::printf("rope_table_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
