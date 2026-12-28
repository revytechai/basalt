// q8_0.glsl - reading ggml's block_q8_0 rows (34 bytes: fp16 d, int8 qs[32]) from a buffer of 32-bit words. A block does not
// start on a word, so every read assembles its bytes.
uint q8_byte(uint byte_at) { return (q8_words[byte_at >> 2u] >> ((byte_at & 3u) << 3u)) & 0xFFu; }
int q8_signed(uint byte_at) { return (int(q8_byte(byte_at)) ^ 0x80) - 0x80; }
float q8_scale(uint block_byte) { return unpackHalf2x16(q8_byte(block_byte) | (q8_byte(block_byte + 1u) << 8u)).x; }
// four quants of a block from byte `at` on, packed as an int8 vector (the form the integer dot product takes)
uint q8_word_unaligned(uint at) {
    const uint wi = at >> 2u, sh = (at & 3u) << 3u;
    return sh == 0u ? q8_words[wi] : ((q8_words[wi] >> sh) | (q8_words[wi + 1u] << (32u - sh)));
}
