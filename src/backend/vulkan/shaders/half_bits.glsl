// half_bits.glsl - fp16 bits to and from f32 in integer arithmetic: the conversion to nearest even and the exact widening, with no packHalf2x16 (whose
// rounding a device may choose) and no half-float extension.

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
