// scale_bits.glsl - the smallest power of two not below a magnitude, by the bits of the f32 (the exponent's rounding up). The rule of the dense products: the scale of an
// activation's row a token (dense_code.comp) and the scale of a matrix row (dense_matrix.comp).
uint scale_bits(float amax) {
    uint b = (floatBitsToUint(amax) + 0x007FFFFFu) & 0xFF800000u;   // the smallest power of two not below amax
    return min(b, 0x7E800000u);   // at most 2^126: its inverse is still a normal number (a device divides by multiplying with the inverse and may take a smaller one for 0). A value above it codes to
                                  // less than 4, which fp16 holds as well
}
