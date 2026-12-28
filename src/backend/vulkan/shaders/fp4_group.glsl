// fp4_group.glsl - fp4_decode.glsl's row_dot for a GROUP of up to 16 activation rows against one weight row: the weights of a sub-block are decoded once, then each row of the group takes
// its own dot and its own add, the operations of row_dot in its order (a sub-block's values in order, `dot += w * a` with no fused multiply-add, `acc += scale * dot`, the sub-blocks
// l, l + 64, ... of an invocation, the same fixed tree), so a row's result is the bits row_dot gives it alone. Included after fp4_decode.glsl.
//
// `abase[p]` is where the group's pair p reads its activation row in `act` (n values).
const uint kGroupRows = 16u;

void row_dot_group(uint row_byte, const uint abase[16], uint n, uint count, out float res[16]) {
    precise float acc[16];
    for (uint p = 0u; p < kGroupRows; ++p) acc[p] = 0.0;
#ifdef FMT_MXFP8
    const uint subs = n / 32u;
    for (uint s = LANE; s < subs; s += kLocal) {
        const uint block = row_byte + (s >> 2u) * 132u;
        const uint sub = s & 3u;
        const float scale = ue8m0_scale((BLOB_WORD(block >> 2u) >> (sub << 3u)) & 0xFFu);
        const uint codes = (block + 4u + sub * 32u) >> 2u;
        float v[32];
        for (uint w = 0u; w < 8u; ++w) {
            const uint word = BLOB_WORD(codes + w);
            for (uint b = 0u; b < 4u; ++b) v[w * 4u + b] = e4m3_value((word >> (b << 3u)) & 0xFFu);
        }
        for (uint p = 0u; p < count; ++p) {
            precise float dot = 0.0;
            for (uint j = 0u; j < 32u; ++j) dot += v[j] * act[abase[p] + s * 32u + j];
            acc[p] += scale * dot;
        }
    }
#else
    const uint subs = n / 16u;
    for (uint s = LANE; s < subs; s += kLocal) {
        const uint block = row_byte + (s >> 2u) * 36u;
        const uint sub = s & 3u;
        const float scale = ue4m3_scale((BLOB_WORD(block >> 2u) >> (sub << 3u)) & 0xFFu);
        const uint codes = (block + 4u + sub * 8u) >> 2u;
        float lo[8], hi[8];
        for (uint w = 0u; w < 2u; ++w) {
            const uint word = BLOB_WORD(codes + w);
            for (uint b = 0u; b < 4u; ++b) {
                const uint byte_ = (word >> (b << 3u)) & 0xFFu;
                lo[w * 4u + b] = float(FP4_VALUE(byte_ & 15u));
                hi[w * 4u + b] = float(FP4_VALUE(byte_ >> 4u));
            }
        }
        for (uint p = 0u; p < count; ++p) {
            precise float dot = 0.0;
            for (uint j = 0u; j < 8u; ++j) {
                dot += lo[j] * act[abase[p] + s * 16u + j];
                dot += hi[j] * act[abase[p] + s * 16u + j + 8u];
            }
            acc[p] += scale * dot;
        }
    }
#endif
    for (uint p = 0u; p < count; ++p) res[p] = tree_sum(acc[p]);
}
