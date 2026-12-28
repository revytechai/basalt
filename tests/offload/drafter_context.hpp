// tests/offload/drafter_context.hpp - the drafter's own tokens against the text they must stand in: a comparison that reads the text must not read past it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tiny {

/// true when the text holds `n` tokens from `from`: the text must have all of them, or a comparison of the context against the text reads past it.
inline bool context_fits(const std::vector<int32_t>& text, int64_t from, size_t n) {
    if (from < 0 || (uint64_t) from > text.size()) return false;
    return n <= text.size() - (size_t) from;
}

/// true when the context is the text's own tokens from `from`: a context that does not fit the text is no match, never a read past the text.
inline bool context_matches(const std::vector<int32_t>& text, const std::vector<int32_t>& context, int64_t from) {
    if (!context_fits(text, from, context.size())) return false;
    return std::equal(context.begin(), context.end(), text.begin() + (std::ptrdiff_t) from);
}

}  // namespace tiny
