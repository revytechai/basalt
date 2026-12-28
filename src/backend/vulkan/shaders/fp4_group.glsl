// fp4_group.glsl - fp4_decode.glsl's row_dot for a GROUP of up to 16 activation rows against one weight row: the weights of a sub-block are decoded once, then each row of the group takes
// its own dot and its own add, the operations of row_dot in its order (a sub-block's values in order, `dot += w * a` with no fused multiply-add, `acc += scale * dot`, the sub-blocks
// l, l + 64, ... of an invocation, the same fixed tree), so a row's result is the bits row_dot gives it alone. Included after fp4_decode.glsl.
//
// `abase[p]` is where the group's pair p reads its activation row in `act` (n values).
const uint kGroupRows = 16u;
#ifndef FMT_MXFP8
layout(std430, binding = 2) readonly buffer ActFours { vec4 act4[]; };   // `act` again, four values a load

// twice the E2M1 value of the low four bits of each byte (kFp4Values without the table: an index that differs between the invocations may serialise them)
float code_value(uint n) {
    const float m = float((0xC8643210u >> ((n & 7u) << 2u)) & 15u);
    return (n & 8u) != 0u ? -m : m;
}
vec4 code_fours(uint word) { return vec4(code_value(word & 15u), code_value((word >> 8u) & 15u), code_value((word >> 16u) & 15u), code_value((word >> 24u) & 15u)); }

// row_dot with the activation read from `act` one value at a time, wherever it starts (row_dot itself may read it from shared memory, which a group does not fill)
float row_dot_act(uint row_byte, uint act_at, uint n) {
    precise float acc = 0.0;
    for (uint s = LANE; s < n / 16u; s += kLocal) {
        const uint block = row_byte + (s >> 2u) * 36u, sub = s & 3u, codes = (block + 4u + sub * 8u) >> 2u;
        precise float dot = 0.0;
        for (uint j = 0u; j < 8u; ++j) {
            const uint byte_ = (BLOB_WORD(codes + (j >> 2u)) >> ((j & 3u) << 3u)) & 0xFFu;
            dot += code_value(byte_ & 15u) * act[act_at + s * 16u + j];
            dot += code_value(byte_ >> 4u) * act[act_at + s * 16u + j + 8u];
        }
        acc += ue4m3_scale((BLOB_WORD(block >> 2u) >> (sub << 3u)) & 0xFFu) * dot;
    }
    return tree_sum(acc);
}
#endif

void row_dot_group(uint row_byte, const uint abase[16], uint n, uint count, out float res[16]) {
#ifndef FMT_MXFP8
    if ((abase[0] & 3u) != 0u) {   // rows that do not start on four values (they lie n apart, a multiple of 16: all or none): one at a time
        for (uint p = 0u; p < count; ++p) res[p] = row_dot_act(row_byte, abase[p], n);
        return;
    }
#endif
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
        const uint w0 = BLOB_WORD(codes), w1 = BLOB_WORD(codes + 1u);
        const vec4 lo0 = code_fours(w0), hi0 = code_fours(w0 >> 4u), lo1 = code_fours(w1), hi1 = code_fours(w1 >> 4u);
        for (uint p = 0u; p < count; ++p) {
            const uint at = (abase[p] >> 2u) + s * 4u;
            const vec4 a0 = act4[at], a1 = act4[at + 1u], a2 = act4[at + 2u], a3 = act4[at + 3u];
            precise float dot = 0.0;
            dot += lo0.x * a0.x;
            dot += hi0.x * a2.x;
            dot += lo0.y * a0.y;
            dot += hi0.y * a2.y;
            dot += lo0.z * a0.z;
            dot += hi0.z * a2.z;
            dot += lo0.w * a0.w;
            dot += hi0.w * a2.w;
            dot += lo1.x * a1.x;
            dot += hi1.x * a3.x;
            dot += lo1.y * a1.y;
            dot += hi1.y * a3.y;
            dot += lo1.z * a1.z;
            dot += hi1.z * a3.z;
            dot += lo1.w * a1.w;
            dot += hi1.w * a3.w;
            acc[p] += scale * dot;
        }
    }
#endif
    for (uint p = 0u; p < count; ++p) res[p] = tree_sum(acc[p]);
}

#ifndef FMT_MXFP8
// two weight rows (the gate's and the up's) against the group's activations in one pass: a load serves both, and each sum is row_dot_group's
void row_dot_group_two(uint gate_byte, uint up_byte, const uint abase[16], uint n, uint count, out float g[16], out float u[16]) {
    precise float ag[16], au[16];
    for (uint p = 0u; p < kGroupRows; ++p) { ag[p] = 0.0; au[p] = 0.0; }
    const uint subs = n / 16u;
    for (uint s = LANE; s < subs; s += kLocal) {
        const uint sub = s & 3u, at_g = gate_byte + (s >> 2u) * 36u, at_u = up_byte + (s >> 2u) * 36u;
        const float sg = ue4m3_scale((BLOB_WORD(at_g >> 2u) >> (sub << 3u)) & 0xFFu), su = ue4m3_scale((BLOB_WORD(at_u >> 2u) >> (sub << 3u)) & 0xFFu);
        const uint cg = (at_g + 4u + sub * 8u) >> 2u, cu = (at_u + 4u + sub * 8u) >> 2u;
        const uint g0 = BLOB_WORD(cg), g1 = BLOB_WORD(cg + 1u), u0 = BLOB_WORD(cu), u1 = BLOB_WORD(cu + 1u);
        const vec4 lg0 = code_fours(g0), hg0 = code_fours(g0 >> 4u), lg1 = code_fours(g1), hg1 = code_fours(g1 >> 4u);
        const vec4 lu0 = code_fours(u0), hu0 = code_fours(u0 >> 4u), lu1 = code_fours(u1), hu1 = code_fours(u1 >> 4u);
        for (uint p = 0u; p < count; ++p) {
            const uint at = (abase[p] >> 2u) + s * 4u;
            const vec4 a0 = act4[at], a1 = act4[at + 1u], a2 = act4[at + 2u], a3 = act4[at + 3u];
            precise float dg = 0.0, du = 0.0;
            dg += lg0.x * a0.x;
            dg += hg0.x * a2.x;
            dg += lg0.y * a0.y;
            dg += hg0.y * a2.y;
            dg += lg0.z * a0.z;
            dg += hg0.z * a2.z;
            dg += lg0.w * a0.w;
            dg += hg0.w * a2.w;
            dg += lg1.x * a1.x;
            dg += hg1.x * a3.x;
            dg += lg1.y * a1.y;
            dg += hg1.y * a3.y;
            dg += lg1.z * a1.z;
            dg += hg1.z * a3.z;
            dg += lg1.w * a1.w;
            dg += hg1.w * a3.w;
            du += lu0.x * a0.x;
            du += hu0.x * a2.x;
            du += lu0.y * a0.y;
            du += hu0.y * a2.y;
            du += lu0.z * a0.z;
            du += hu0.z * a2.z;
            du += lu0.w * a0.w;
            du += hu0.w * a2.w;
            du += lu1.x * a1.x;
            du += hu1.x * a3.x;
            du += lu1.y * a1.y;
            du += hu1.y * a3.y;
            du += lu1.z * a1.z;
            du += hu1.z * a3.z;
            du += lu1.w * a1.w;
            du += hu1.w * a3.w;
            ag[p] += sg * dg;
            au[p] += su * du;
        }
    }
    for (uint p = 0u; p < count; ++p) g[p] = tree_sum(ag[p]);
    for (uint p = 0u; p < count; ++p) u[p] = tree_sum(au[p]);
}
#endif

