// e4m3.glsl - OCP FP8 E4M3 by arithmetic on the code's fields: no FP8 hardware, no table.

// a float of the form (1 + m / 8) * 2^e, or m * 2^-9 for a subnormal code, from the code's fields by exponent-field arithmetic
float e4m3_magnitude(uint e, uint m) {
    if (e == 0u) return float(m) * 0.001953125;   // m * 2^-9
    return uintBitsToFloat(((e + 120u) << 23u) | (m << 20u));   // e - 7 + 127
}

// E4M3 with its sign; the NaN code (S.1111.111) reads as 0, as ggml's decoder has it
float e4m3_value(uint code) {
    const uint e = (code >> 3u) & 15u, m = code & 7u;
    if (e == 15u && m == 7u) return 0.0;
    const float v = e4m3_magnitude(e, m);
    return (code & 0x80u) != 0u ? -v : v;
}
