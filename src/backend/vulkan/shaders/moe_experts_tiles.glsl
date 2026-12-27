// moe_experts_tiles.glsl - what moe_experts_mma.comp computes, without its interface: the sizes, the decode, the shared-memory layout, the tiles, the step and the outputs. IT IS ALSO C++:
// moe_experts_tiles_test.cpp includes this very text with stand-ins for the matrix types and the built-ins and runs it for every matrix shape. That is the only test of a shape (16 x 16 x 16, K = 16) that
// no software driver lists. So: only what GLSL and C++ both read, no `layout`, no `shared`, no swizzles.
// Expects M, N, K, LANES, SG, ORDERED, DOWN, the types ACC, WEIGHTS, CODES, and the names pc, blob_words, codes, scales, s_w, s_d, emit.
// the codes of an NVFP4 weight block (moe_experts_nvfp4.glsl): the E2M1 value of a code and the UE4M3 scale of a block, the same decode as moe_experts_one.comp's
#include "moe_experts_nvfp4.glsl"

uint pack2(uint c, uint shift, float scale) { return packHalf2x16(vec2(fp4_twice(c >> shift), fp4_twice(c >> (shift + 8u))) * scale); }

// the 4 tiles' weights from value k0 on: an invocation decodes 16-value groups (three loads, eight words each)
void stage_weights(uint blob, uint k0) {
    for (uint i = gl_LocalInvocationID.x; i < kRowTiles * 8u * M; i += LANES) {
        const uint m = i % M, g = i / M % 8u, tile = i / M / 8u, sub = g % 4u;
#if DOWN
        const uint wbase = (blob + pc.up_off) / 4u, row = gl_WorkGroupID.x * kOutRows + tile * M + m;
#else
        const uint wbase = (tile < 2u ? blob : blob + pc.up_off) / 4u, row = gl_WorkGroupID.x * kOutRows + tile % 2u * M + m;
#endif
        const uint block = wbase + row * (pc.row_bytes / 4u) + (k0 / 64u + g / 4u) * 9u, at = i * 8u;
        const float scale = ue4m3_scale(blob_words[block] >> (sub * 8u));
        const uint c0 = blob_words[block + 1u + sub * 2u], c1 = blob_words[block + 2u + sub * 2u];
        s_w[at] = pack2(c0, 0u, scale);
        s_w[at + 1u] = pack2(c0, 16u, scale);
        s_w[at + 2u] = pack2(c1, 0u, scale);
        s_w[at + 3u] = pack2(c1, 16u, scale);
        s_w[at + 4u] = pack2(c0, 4u, scale);
        s_w[at + 5u] = pack2(c0, 20u, scale);
        s_w[at + 6u] = pack2(c1, 4u, scale);
        s_w[at + 7u] = pack2(c1, 20u, scale);
    }
}

// the step's scales of this subgroup's pairs. They go through shared memory because a matrix load needs an address of 16 bytes and a group may start at any pair; a place past the group's pairs has
// none and gets 0.
void stage_scales(uint first, uint count, uint k0) {
    for (uint i = gl_SubgroupInvocationID; i < kPairTiles * 4u * N; i += SG) {
        const uint r = (gl_SubgroupID * kPairTiles + i / N / 4u) * N + i % N;
        s_d[gl_SubgroupID * (kPairTiles * 4u * N) + i] = r < count ? scales[(first + r) * (pc.n_in / 32u) + k0 / 32u + i / N % 4u] : 0.0;
    }
}

#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
// A 16-value group is one K of 16 or two of 8: the second eight have a name of their own (w.., y..), used only then.
// group h of block b + j: the codes of pair tile n
#define LOAD_CODES(n, j, h)                                                                                                                           \
    CODES x##n##j##h;                CODES y##n##j##h;                                                                                               \
    coopMatLoad(x##n##j##h, codes, ((pair0 + uint(n) * N) * pc.n_in + k0 + (b + uint(j)) * 32u + uint(h) * 16u) / 2u, pc.n_in / 2u, COL);             \
    if (K == 8u) coopMatLoad(y##n##j##h, codes, ((pair0 + uint(n) * N) * pc.n_in + k0 + (b + uint(j)) * 32u + uint(h) * 16u + 8u) / 2u, pc.n_in / 2u, COL);
// the scales of block b + j, one row for all M: the stride is 0
#define LOAD_SCALES(n, j)                                                                                                                             \
    ACC d##n##j;                                                                                                                                      \
    coopMatLoad(d##n##j, s_d, ((gl_SubgroupID * kPairTiles + uint(n)) * 4u + b + uint(j)) * N, 0u, ROW);
#define LOAD_PAIRS(n)                                                                                                                                 \
    LOAD_CODES(n, 0, 0) LOAD_CODES(n, 0, 1) LOAD_CODES(n, 1, 0) LOAD_CODES(n, 1, 1)                                                                   \
    LOAD_SCALES(n, 0) LOAD_SCALES(n, 1)
// the same group of row tile m's weights. The one place that says where a weight tile comes from.
#define LOAD_WEIGHTS(m, j, h)                                                                                                                         \
    WEIGHTS a##j##h;               WEIGHTS w##j##h;                                                                                                   \
    coopMatLoad(a##j##h, s_w, ((uint(m) * 8u + (b + uint(j)) * 2u + uint(h)) * M) * 8u + wait, 8u, ROW);                                              \
    if (K == 8u) coopMatLoad(w##j##h, s_w, ((uint(m) * 8u + (b + uint(j)) * 2u + uint(h)) * M) * 8u + 4u + wait, 8u, ROW);
#define PRODUCT(p, n, j, h)                                                                                                                           \
    ACC p = coopMatMulAdd(a##j##h, x##n##j##h, z);                                                                                                    \
    if (K == 8u) p = coopMatMulAdd(w##j##h, y##n##j##h, p);
// blocks b and b + 1 of row tile m and pair tile n into their accumulator. z is +0.0 always; ORDERED makes it from the accumulator written before (`prev`), by an AND with a 0 the compiler does not
// know, so the products have to wait for it.
#define TILE(m, n, prev)                                                                                                                              \
    {                                                                                                                                                 \
        const ACC z = ACC(ORDERED != 0u ? uintBitsToFloat(floatBitsToUint(prev[0]) & zero) : 0.0);                                                    \
        PRODUCT(p0, n, 0, 0)                                                                                                                          \
        PRODUCT(q0, n, 0, 1)                                                                                                                          \
        PRODUCT(p1, n, 1, 0)                                                                                                                          \
        PRODUCT(q1, n, 1, 1)                                                                                                                          \
        precise ACC t0 = (p0 + q0) * d##n##0;                                                                                                         \
        precise ACC t1 = (p1 + q1) * d##n##1;                                                                                                         \
        precise ACC next = acc##m##n + (t0 + t1);                                                                                                     \
        acc##m##n = next;                                                                                                                             \
    }
#define ROW_TILE(m, prev, TILES)                                                                                                                      \
    {                                                                                                                                                 \
        const uint wait = ORDERED != 0u ? floatBitsToUint(prev[0]) & zero : 0u;                                                                       \
        LOAD_WEIGHTS(m, 0, 0) LOAD_WEIGHTS(m, 0, 1) LOAD_WEIGHTS(m, 1, 0) LOAD_WEIGHTS(m, 1, 1)                                                       \
        TILES(m, prev)                                                                                                                                \
    }
#define ONE_TILE(m, prev) TILE(m, 0, prev)
#define TWO_TILES(m, prev) TILE(m, 0, prev) TILE(m, 1, acc##m##0)

// the sums of row tile m into half `to` of s_w
#define STORE(m, to)                                                                                                                                  \
    {                                                                                                                                                 \
        const uint at = ((uint(to) * kSubgroups + gl_SubgroupID) * kPairTiles) * M * N;                                                               \
        if (live) coopMatStore(acc##m##0, s_w, at, N, ROW);                                                                                           \
        if (both) coopMatStore(acc##m##1, s_w, at + M * N, N, ROW);                                                                                   \
    }

// the outputs of the sums in s_w, only the places the group has: two row tiles of down, or a tile of gate and one of up
void emit_sums(uint first, uint count, uint n0, vec3 tail) {
    const uint half_words = kSubgroups * kPairTiles * M * N, rows = DOWN != 0 ? 2u * M : M;
    for (uint i = gl_LocalInvocationID.x; i < rows * count; i += LANES) {
        const uint r = i / rows, m = i % rows, e = (r / N) * M * N + m % M * N + r % N;
#if DOWN
        emit(first + r, n0 + m, uintBitsToFloat(s_w[m / M * half_words + e]), 0.0, tail);
#else
        emit(first + r, n0 + m, uintBitsToFloat(s_w[e]), uintBitsToFloat(s_w[half_words + e]), tail);
#endif
    }
}

// One matrix a declaration: glslang 14 (Ubuntu 24.04) loses the matrix's use for the second name of a list and refuses it, or hands on a matrix of the wrong use.
#define ACCUMULATORS ACC acc00 = ACC(0.0); ACC acc01 = ACC(0.0); ACC acc10 = ACC(0.0); ACC acc11 = ACC(0.0); ACC acc20 = ACC(0.0); ACC acc21 = ACC(0.0); ACC acc30 = ACC(0.0); ACC acc31 = ACC(0.0);
// blocks b = 0 to 3 of the step from k0 on, for a subgroup with two tiles of pairs (`both`), one (`live`) or none
#define STEP                                                                                                                                          \
    if (both) {                                                                                                                                       \
        for (uint b = 0u; b < 4u; b += 2u) {                                                                                                          \
            LOAD_PAIRS(0)                                                                                                                             \
            LOAD_PAIRS(1)                                                                                                                             \
            ROW_TILE(0, acc31, TWO_TILES)                                                                                                             \
            ROW_TILE(1, acc01, TWO_TILES)                                                                                                             \
            ROW_TILE(2, acc11, TWO_TILES)                                                                                                             \
            ROW_TILE(3, acc21, TWO_TILES)                                                                                                             \
        }                                                                                                                                             \
    } else if (live) {                                                                                                                                \
        for (uint b = 0u; b < 4u; b += 2u) {                                                                                                          \
            LOAD_PAIRS(0)                                                                                                                             \
            ROW_TILE(0, acc30, ONE_TILE)                                                                                                              \
            ROW_TILE(1, acc00, ONE_TILE)                                                                                                              \
            ROW_TILE(2, acc10, ONE_TILE)                                                                                                              \
            ROW_TILE(3, acc20, ONE_TILE)                                                                                                              \
        }                                                                                                                                             \
    }
