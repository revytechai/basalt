// include/basalt/backend/sampler_reference.hpp - the sampler on the host: the reference every backend's sampler is held to.
//
// The stages are the engine's chain in its order (kernels/sampler.hpp): penalties, top_k, top_a, tfs, typical, top_p, min_p,
// the temperature stage, xtc, then the pick.
// The pick draws Philox 4x32-10 at (seed, counter + row), integer-only, the same stream the engine's GPU sampler uses, so one seed gives one
// token on the host and on a device. Every float operation here is the one a shader does, in the same order (sequential sums over
// the kept list, ties to the lowest index), so the choices are bit-equal wherever the device's exp agrees with expf to within the
// distance of a draw from a boundary.
#pragma once

#include "basalt/backend/backend.hpp"

#include <cstdint>

namespace basalt::backend {

/// The stream a draw is on (the sampler's pick is 0; the engine's GPU sampler tags its other draws apart).
inline constexpr uint32_t kPhiloxPick = 0;

/// A uniform in [0, 1) from Philox 4x32-10 at (seed, counter) on the stream `purpose`: 24 bits, so never 1.0.
float philox_uniform(uint64_t seed, uint64_t counter, uint32_t purpose = kPhiloxPick);

/// The token one row's logits sample to. Any top_k: 0 or above 64 sorts the whole row (the wide path), and then
/// the stages that work on a short list (top_a, tfs, typical, xtc, dynamic temperature, smoothing) are refused. The reason of a refusal (those, no logits or no number among them, a history
/// without tokens, min_keep below 0) is in `why` and the token is -1.
int sample_reference(const float* logits, int n_vocab, const int32_t* history, int n_history, const SamplerParams& p, uint64_t row, std::string* why = nullptr);

}  // namespace basalt::backend
