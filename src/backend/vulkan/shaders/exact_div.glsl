// exact_div.glsl - a quotient rounded to nearest, ties to even, on ANY conforming driver. Vulkan allows a division a few ulp of error and a driver may compile
// 1.0 / d to a fast reciprocal (NVIDIA does); a value that lands on or beside a tie then rounds to another integer code than the CPU engine gives it. The ops that
// round to int8 (the Q8_0 activation, the int8 KV cache, the W8A8 head) take their scale and its reciprocal from here, so their bytes are the CPU's whatever the device's
// own division does. Integer arithmetic only: the mantissas divide by the shift-and-subtract rule (26 quotient digits, then the guard digit and a sticky bit give the
// round), so nothing depends on a floating-point unit's reciprocal or fused operations.
//
// div_rne(a, b) is exact for a >= 0 and b > 0 whose quotient is a normal float; a zero numerator gives zero. Anything else (a subnormal or non-finite operand, a
// subnormal or overflowing quotient) takes the hardware division: the Q8_0 scale amax / 127 of a block of subnormal values is the one such case, and it is not exact.

float div_rne(float a, float b) {
    const uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
    if ((ua << 1u) == 0u) return 0.0;
    const uint ea = (ua >> 23u) & 0xFFu, eb = (ub >> 23u) & 0xFFu;
    if (ea == 0u || ea == 255u || eb == 0u || eb == 255u || (ua >> 31u) != 0u || (ub >> 31u) != 0u) return a / b;
    const uint mb = (ub & 0x7FFFFFu) | 0x800000u;
    uint r = (ua & 0x7FFFFFu) | 0x800000u, q = 0u;
    for (int i = 0; i < 26; ++i) {   // r < mb < 2^24 before each step, so r * 2 < 2^25
        q <<= 1u;
        if (r >= mb) { r -= mb; q |= 1u; }
        r <<= 1u;
    }
    int e = int(ea) - int(eb) + 127;
    uint mant, guard, sticky;
    if ((q >> 25u) != 0u) {   // the quotient is in [1, 2): 24 digits, the guard digit, the rest
        mant = q >> 2u;
        guard = (q >> 1u) & 1u;
        sticky = (q & 1u) | (r != 0u ? 1u : 0u);
    } else {                  // in (0.5, 1)
        mant = q >> 1u;
        guard = q & 1u;
        sticky = r != 0u ? 1u : 0u;
        e -= 1;
    }
    if (guard != 0u && (sticky != 0u || (mant & 1u) != 0u)) ++mant;
    if (mant == 0x1000000u) { mant = 0x800000u; e += 1; }
    if (e <= 0 || e >= 255) return a / b;
    return uintBitsToFloat((uint(e) << 23u) | (mant & 0x7FFFFFu));
}

// the same for a numerator of either sign
float div_rne_signed(float a, float b) {
    return a < 0.0 ? -div_rne(-a, b) : div_rne(a, b);
}
