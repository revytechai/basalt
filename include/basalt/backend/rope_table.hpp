// include/basalt/backend/rope_table.hpp - the rotary angle table the rope op takes, built on the host.
//
// A shader never computes an angle: a table of cos and sin per position and pair is made here, in double, from the engine's
// own scaling contract (kernels/rope_scaling.hpp: none, linear, YaRN with its ramp and its magnitude correction), and cast to
// f32. Row `pos` holds n_rot values: the cos of the n_rot/2 pairs, then their sin, each already multiplied by the scaling's
// magnitude correction.
#pragma once

#include "basalt/kernels/rope_scaling.hpp"

#include <cstdint>
#include <vector>

namespace basalt::backend {

/// n_positions rows of n_rot f32 (n_rot even): row pos = [cos(pair 0..n_rot/2-1) * mscale, sin(...) * mscale].
std::vector<float> build_rope_table(const kernels::RopeScaling& scaling, int n_rot, int n_positions);

/// The rows of interleaved M-RoPE for `n_rows` tokens, each with its own (t, h, w) positions `thw` [n_rows][3]: pair i of a row takes the angle of the
/// position of component i % 3 (t, h, w, t, h, ...), with the scaling's frequencies, ramp and magnitude correction of its own pair index. The rope op
/// reads row r for the token whose position is r, so a caller passes positions 0 .. n_rows - 1. Text has t = h = w, and a row is then the table's row of
/// that position, bit for bit.
std::vector<float> build_mrope_rows(const kernels::RopeScaling& scaling, int n_rot, const int32_t* thw, int n_rows);

}  // namespace basalt::backend
