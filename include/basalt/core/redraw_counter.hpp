// include/basalt/core/redraw_counter.hpp - the draw number of a row that is drawn again: the row's own number with a bit of the mask or of the bias.
//
// A refused draw says something about its number, so a row drawn again after a refusal must not draw with it: the redraw's counter is the row's own
// counter with a bit flipped, and the bit says what refused the token (a mask, a bias, or both). The rule is here, in a header of its own that needs no
// device header, so the device session (core/head_draws.hpp) and the host session (model/op_session.cpp) keep one rule.
#pragma once

#include <cstdint>

namespace basalt::core {

/// High counter bits XORed into a redraw's Philox counter so a masked or biased redraw never reuses the refused pick's
/// uniform draw, and mask redraws stay independent of bias-only redraws.
inline constexpr uint64_t kRedrawMaskBit = 1ull << 63;
inline constexpr uint64_t kRedrawBiasBit = 1ull << 62;

/// Counter for a row redraw: flips `kRedrawMaskBit` when masked, else `kRedrawBiasBit` when a redraw bias overrides the
/// request's bias, else leaves `counter` unchanged.
inline uint64_t redraw_counter(uint64_t counter, bool has_mask, bool has_bias) noexcept {
    if (has_mask) return counter ^ kRedrawMaskBit;
    if (has_bias) return counter ^ kRedrawBiasBit;
    return counter;
}

}  // namespace basalt::core
