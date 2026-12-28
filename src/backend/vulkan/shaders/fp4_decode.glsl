// fp4_decode.glsl - reading ggml's NVFP4 and MXFP8 rows of an expert blob from a buffer of 32-bit words, and the dot of one row
// with an f32 activation. Included by moe_gate_up.comp and moe_down.comp after they declare `blob_words` (binding 0) and `act`
// (binding 2); FMT_MXFP8 selects the format, the default is NVFP4. Nothing here needs FP8 or FP4 hardware, a subgroup operation or
// a wide float: the codes decode by table and bit arithmetic, the sums are f32 and the workgroup's sum is a fixed shared-memory
// tree, so a row's result is the same bits at any subgroup size and for any other row in flight.
//
// The blob words are read through BLOB_WORD(i) (a word index): by default the `blob_words` array of binding 0, or whatever the including shader
// defines before this include (the by-address shaders read through a pointer).
#ifndef BLOB_WORD
#define BLOB_WORD(i) blob_words[i]
#endif
//
// NVFP4 block, 36 bytes for 64 values: four UE4M3 scales (one a 16-value sub-block), then 32 code bytes; sub-block s keeps its codes
// in bytes 8 s .. 8 s + 7, byte j holding value j (low nibble) and value j + 8 (high nibble).
// MXFP8 block, 132 bytes for 128 values: four UE8M0 scales (one a 32-value sub-block), then 128 E4M3 codes, a sub-block's 32 contiguous.
#include "tree64.glsl"
#include "e4m3.glsl"

// twice the E2M1 values (ggml's kvalues_fp4): the scale decode below carries the halving
const int kFp4Values[16] = int[16](0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
#ifdef STAGE_ACT
// MICROBENCH VARIANT: the activation row read from shared memory, loaded once a workgroup by the shader's main (g_act_base: the first element of the staged row in `act`; the staged row is at most 2048 values)
shared float s_act[2048];
uint g_act_base;
#define ACT_AT(i) s_act[(i) - g_act_base]
#else
#define ACT_AT(i) act[i]
#endif
#ifdef FP4_ARITH
// MICROBENCH VARIANT: the same twice-E2M1 integers by arithmetic, no table (a divergent index into a constant array may serialise): magnitude m = n & 7 gives 0 1 2 3 4 6 8 12 as
// m < 2 ? m : (2 + (m & 1)) << ((m >> 1) - 1); the sign is bit 3
int fp4_twice(uint n) {
    const uint m = n & 7u;
    const int mag = m < 2u ? int(m) : int(2u + (m & 1u)) << int((m >> 1u) - 1u);
    return (n & 8u) != 0u ? -mag : mag;
}
#define FP4_VALUE(n) fp4_twice(n)
#else
#define FP4_VALUE(n) kFp4Values[n]
#endif

// UE4M3 as ggml decodes it: bit 7 ignored, the zero code and the NaN code (0x7F) give 0, and the value is halved
float ue4m3_scale(uint code) {
    code &= 0x7Fu;
    if (code == 0u || code == 0x7Fu) return 0.0;
    return e4m3_magnitude((code >> 3u) & 15u, code & 7u) * 0.5;
}

// UE8M0: 2^(u - 127), the NaN code 0xFF as 0, the zero code as the subnormal 2^-127
float ue8m0_scale(uint u) {
    if (u == 0xFFu) return 0.0;
    return uintBitsToFloat(u == 0u ? 0x00400000u : (u << 23u));
}

// the row of `n` values starting at byte `row_byte` of the blob buffer, against act[act_at ..]: each invocation takes the
// sub-blocks l, l + 64, ... in order and the tree adds the 64 partial sums
float row_dot(uint row_byte, uint act_at, uint n) {
    precise float acc = 0.0;
#ifdef FMT_MXFP8
    const uint subs = n / 32u;
    for (uint s = gl_LocalInvocationID.x; s < subs; s += kLocal) {
        const uint block = row_byte + (s >> 2u) * 132u;
        const uint sub = s & 3u;
        const float scale = ue8m0_scale((BLOB_WORD(block >> 2u) >> (sub << 3u)) & 0xFFu);
        const uint codes = (block + 4u + sub * 32u) >> 2u;
        precise float dot = 0.0;
        for (uint w = 0u; w < 8u; ++w) {
            const uint word = BLOB_WORD(codes + w);
            for (uint b = 0u; b < 4u; ++b) dot += e4m3_value((word >> (b << 3u)) & 0xFFu) * act[act_at + s * 32u + w * 4u + b];
        }
        acc += scale * dot;
    }
#else
    const uint subs = n / 16u;
    for (uint s = LANE; s < subs; s += kLocal) {
        const uint block = row_byte + (s >> 2u) * 36u;
        const uint sub = s & 3u;
        const float scale = ue4m3_scale((BLOB_WORD(block >> 2u) >> (sub << 3u)) & 0xFFu);
        const uint codes = (block + 4u + sub * 8u) >> 2u;
        precise float dot = 0.0;
        for (uint w = 0u; w < 2u; ++w) {
            const uint word = BLOB_WORD(codes + w);
            for (uint b = 0u; b < 4u; ++b) {
                const uint byte_ = (word >> (b << 3u)) & 0xFFu;
                const uint j = w * 4u + b;   // the byte's low nibble is value j, its high nibble value j + 8
                dot += float(FP4_VALUE(byte_ & 15u)) * ACT_AT(act_at + s * 16u + j);
                dot += float(FP4_VALUE(byte_ >> 4u)) * ACT_AT(act_at + s * 16u + j + 8u);
            }
        }
        acc += scale * dot;
    }
#endif
    return tree_sum(acc);
}

// What becomes of an expert's dots, for every shader and every group size: a window of drafts must give a token the bits its own step gives it, so the one pair of a step and the pairs of a
// window end in these two functions, and every operation is `precise`: no driver may fuse or rearrange it in one place and not in the other. exp() and the division are the driver's own.
// `blob` is the expert's first byte; the includer's push block has tail_off and limit.

// h of one row from its gate and up dots: each times its NVFP4 scale, the gate capped and the up value clamped to +-limit (limit > 0), then silu(gate) * up
float expert_hidden(float gate_dot, float up_dot, uint blob) {
    precise float g = gate_dot;
    precise float u = up_dot;
#ifndef FMT_MXFP8
    g *= uintBitsToFloat(BLOB_WORD((blob + pc.tail_off) >> 2u));
    u *= uintBitsToFloat(BLOB_WORD((blob + pc.tail_off + 4u) >> 2u));
#endif
    if (pc.limit > 0.0) {
        g = min(g, pc.limit);
        u = max(min(u, pc.limit), -pc.limit);
    }
    precise float h = g / (1.0 + exp(-g)) * u;
    return h;
}

// y of one row from its down dot, times its NVFP4 scale
float expert_output(float down_dot, uint blob) {
    precise float y = down_dot;
#ifndef FMT_MXFP8
    y *= uintBitsToFloat(BLOB_WORD((blob + pc.tail_off + 8u) >> 2u));
#endif
    return y;
}
