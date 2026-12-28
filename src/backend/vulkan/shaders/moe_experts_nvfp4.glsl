// moe_experts_nvfp4.glsl - the codes of an NVFP4 weight block, as the expert kernels that read the blob themselves need them: the E2M1 value of a code (twice: the scale carries the halving) and the
// UE4M3 scale of a block. Shared by moe_experts_tiles.glsl (the fp16 cooperative-matrix experts) and moe_experts_one.comp (the one-token experts), so the two read the same weights the same way.

// twice the E2M1 values (ggml's kvalues_fp4), by the bits and not by a table: a divergent index into a constant array may serialise
float fp4_twice(uint n) {
    const float m = float((0xC8643210u >> ((n & 7u) << 2u)) & 15u);
    return (n & 8u) != 0u ? -m : m;
}

// UE4M3 as ggml decodes it: bit 7 ignored, the zero code and the NaN code (0x7F) give 0, and the value is halved (the same decode as fp4_decode.glsl's ue4m3_scale)
float ue4m3_scale(uint code) {
    code &= 0x7Fu;
    if (code == 0u || code == 0x7Fu) return 0.0;
    const uint e = (code >> 3u) & 15u, m = code & 7u;
    return (e == 0u ? float(m) * 0.001953125 : uintBitsToFloat(((e + 120u) << 23u) | (m << 20u))) * 0.5;
}
