// tests/offload/op_session_shared.hpp - the vocabulary's ids, the way the session tests work with them: the type of a text, the parameters of a sampler, two texts in one and a random draw
// of them. This is the part of the tests that read a session (op_session_draft_test, op_sessions_test) that was written twice.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "tiny_model.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace tiny {

/// The ids of a text: the tokens the vocabulary holds.
using Ids = std::vector<int32_t>;

/// The parameters of a sampler, as the requests of a session carry them.
using Sampling = basalt::kernels::SamplerParams;

/// Two texts of ids in one: the first, then the second.
inline Ids operator+(Ids a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

/// n ids drawn from the vocabulary: the same text every time for a seed.
inline Ids some(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    Ids t((size_t) n);
    for (int32_t& x : t) x = (int32_t) (rng() % VOCAB);
    return t;
}

}  // namespace tiny
