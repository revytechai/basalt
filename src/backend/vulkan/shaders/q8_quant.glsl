// q8_quant.glsl - the engine's Q8_0 activation quantizer in shader arithmetic, bit for bit the CPU build's (ggml's from_float): d = amax / 127 in
// f32 and its fp16 rounding, q = x * id rounded to nearest, a tie to even, with id as the build takes it: the NEON build 1 / d, the AVX2 build
// 127 / amax (one division each, so the two give other codes beside a tie; `rule` picks, VulkanDevice::q8_rule). (ggml's scalar reference
// quantize_row_q8_0_ref rounds a tie away from zero with roundf; no optimised quantizer of either architecture does, and this follows them.)
// Included after the shader declares the f32 buffer `x`. The fp16 conversion is integer arithmetic (round to nearest even), not packHalf2x16,
// whose rounding a device may choose.

#include "exact_div.glsl"

// the fp16 bits of a finite f32, round to nearest even, subnormals and overflow to infinity included
uint f32_to_f16_bits(float f) {
    const uint x = floatBitsToUint(f);
    const uint sign = (x >> 16u) & 0x8000u;
    const int exp_ = int((x >> 23u) & 0xFFu) - 127 + 15;
    uint man = x & 0x7FFFFFu;
    if (exp_ >= 31) return sign | 0x7C00u;
    if (exp_ <= 0) {
        if (exp_ < -10) return sign;
        man |= 0x800000u;
        const uint shift = uint(14 - exp_);
        uint h = man >> shift;
        const uint rest = man & ((1u << shift) - 1u), half_ = 1u << (shift - 1u);
        if (rest > half_ || (rest == half_ && (h & 1u) != 0u)) ++h;
        return sign | h;
    }
    uint h = (uint(exp_) << 10u) | (man >> 13u);
    const uint rest = man & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u) != 0u)) ++h;
    return sign | h;
}

float f16_bits_to_f32(uint h) {
    const uint sign = (h & 0x8000u) << 16u;
    const uint exp_ = (h >> 10u) & 0x1Fu, man = h & 0x3FFu;
    if (exp_ == 0u) {   // zero or subnormal: man * 2^-24 exactly
        const float v = float(man) * 5.9604644775390625e-8;
        return (sign != 0u) ? -v : v;
    }
    if (exp_ == 31u) return uintBitsToFloat(sign | 0x7F800000u | (man << 13u));
    return uintBitsToFloat(sign | ((exp_ + 112u) << 23u) | (man << 13u));
}

// the block of 32 values at x[x_at ..]: the stored fp16 scale, and the multiplier of the CPU build's rule (0: 1 / d, NEON; 1: 127 / amax, AVX2)
void q8_block_params(uint x_at, uint rule, out uint d16, out float id) {
    float amax = 0.0;
    for (uint j = 0u; j < 32u; ++j) amax = max(amax, abs(x[x_at + j]));
    precise float d = div_rne(amax, 127.0);   // exact division: a driver's own may be a few ulp off, and a tie then rounds the other way
    if (rule == 1u) id = amax != 0.0 ? div_rne(127.0, amax) : 0.0;
    else id = d != 0.0 ? div_rne(1.0, d) : 0.0;
    d16 = f32_to_f16_bits(d);
}

// v * id rounded to the nearest integer, a tie to the even one (roundEven is exact and mode-free)
int q8_code(float v, float id) {
    precise float t = v * id;
    return int(roundEven(t));
}
