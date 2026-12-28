// tests/offload/rounding_tie.hpp - whether two runs of a model part at a rounding tie of the experts' input. The Q8_0 quantizer rounds each value to a code; two runs whose inputs differ by
// the last bit (the card's experts against the host's: another exponential) take neighbouring codes where the value sits on the edge between them, and one code is some thousandths of the
// experts' output. That is no fault of either run, so from such a step on the logits are held to a wider limit. Everything before it, and every run without a tie, is held to the strict one.
#pragma once

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tie {

using Rows = std::vector<std::vector<std::vector<float>>>;   // [step][layer][values]

constexpr double kNear = 1e-3;     // of a code: two values this close are the same but for rounding
constexpr double kAfterTie = 2e-2;   // the logits' limit from a tie on (one tie was measured at 5.1e-3; a wrong expert moves them by 0.1 and more)

/// The values of a block of 32 in codes, before they are rounded, by the CPU build's rule (q8_quant.glsl).
inline void codes_of(const float* v, float* out) {
    float amax = 0.0f;
    for (int k = 0; k < 32; ++k) amax = std::fmax(amax, std::fabs(v[k]));
    float id = 0.0f;
    if (amax != 0.0f) id = basalt::platform::kArm64 ? 1.0f / (amax / 127.0f) : 127.0f / amax;
    for (int k = 0; k < 32; ++k) out[k] = v[k] * id;
}

enum class Input { Same, Tie, Other };   // the same codes; other codes, every value the same but for rounding; values that differ by more

inline Input compare_input(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.size() % 32 != 0) return Input::Other;   // whole blocks alone
    Input r = Input::Same;
    for (size_t at = 0; at + 32 <= a.size(); at += 32) {
        float u[32], v[32];
        codes_of(a.data() + at, u);
        codes_of(b.data() + at, v);
        for (int k = 0; k < 32; ++k) {
            if (!(std::fabs((double) u[k] - (double) v[k]) <= kNear)) return Input::Other;
            if (std::nearbyint(u[k]) != std::nearbyint(v[k])) r = Input::Tie;
        }
    }
    return r;
}

/// The first step at which the runs part at a tie; the number of steps when they do not. Values that differ by more before any tie are a fault, and no later tie excuses it.
inline size_t first_tie(const Rows& a, const Rows& b) {
    const size_t steps = std::min(a.size(), b.size());
    for (size_t s = 0; s < steps; ++s)
        for (size_t l = 0; l < std::min(a[s].size(), b[s].size()); ++l) {
            const Input r = compare_input(a[s][l], b[s][l]);
            if (r == Input::Tie) return s;
            if (r == Input::Other) return steps;
        }
    return steps;
}

/// The limit of a step's logits.
inline double limit(size_t step, size_t first, double strict) { return step < first ? strict : kAfterTie; }

/// The controls: a value on the edge is a tie, a value beside it is not, and a larger difference is never one, also with a tie after it.
inline bool controls_hold() {
    std::vector<float> on(32, 0.0f), beside, far, plain(32, 0.0f), moved;
    on[0] = plain[0] = moved.emplace_back(127.0f);
    moved.resize(32, 0.0f);
    on[1] = 14.5f;
    beside = far = on;
    beside[1] = std::nextafter(14.5f, 15.0f);
    far[1] = 15.5f;
    plain[1] = 14.25f;
    moved[1] = std::nextafter(14.25f, 15.0f);
    std::vector<float> scaled(32, 0.0f), above;   // a scale that is not one: 1 of 2 is code 63.5
    scaled[0] = 2.0f;
    scaled[1] = 1.0f;
    above = scaled;
    above[1] = std::nextafter(1.0f, 0.0f);
    float codes[32];
    codes_of(scaled.data(), codes);
    const bool scales = codes[0] == 127.0f && codes[1] == 63.5f && compare_input(scaled, above) == Input::Tie;
    return scales && compare_input({1.0f}, {2.0f}) == Input::Other && compare_input(on, on) == Input::Same && compare_input(on, beside) == Input::Tie && compare_input(plain, moved) == Input::Same && compare_input(on, far) == Input::Other &&
           first_tie({{plain}, {on}}, {{moved}, {beside}}) == 1 && first_tie({{on}, {on}}, {{far}, {beside}}) == 2 && first_tie({{on}}, {{on}}) == 1;
}

}  // namespace tie
