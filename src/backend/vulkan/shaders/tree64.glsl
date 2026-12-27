// tree64.glsl - a workgroup of 64 invocations and the sums and maxima over it, in a fixed order that does not depend on the device's
// subgroup size (no subgroup operation is used), so every device gives the same bits. Included by the shaders that reduce this way.
// MICROBENCH VARIANTS (the defaults below are unchanged; only the microbench's builds define these):
//   ROWS_PER_WG=R  a workgroup of 64 * R invocations, R independent groups of 64 each running the same tree on its own row (LANE = the lane in the group, SLICE = the group); every group's sums
//                  are the 64-invocation workgroup's, bit for bit. The shader must call tree_sum from all invocations (no early return before it).
//   TREE_SHUFFLE   the same tree, the levels inside one 32-wide subgroup done with subgroupShuffleDown instead of shared memory and barriers (the order of the additions is the tree's);
//                  needs a subgroup size of 32 (the bench checks) and is for ROWS_PER_WG unset.
//   TOK_PER_WG=T   a workgroup of 64 takes one matrix row for T tokens (the dense matvecs and the head, KernelChoices::dense_tokens): each weight word is loaded and decoded once for the T
//                  tokens, which keep T accumulators; tree_sum_tok / tree_sum_tok_int add them with T trees of 64 (the tree's levels, the same additions in the same order, the barriers
//                  shared). The shader defines TOK_INT first when it sums integers. Not combined with ROWS_PER_WG.
#ifdef ROWS_PER_WG
layout(local_size_x = 64 * ROWS_PER_WG) in;
#define LANE (gl_LocalInvocationID.x & 63u)
#define SLICE (gl_LocalInvocationID.x >> 6u)
#else
layout(local_size_x = 64) in;
#define LANE gl_LocalInvocationID.x
#define SLICE 0u
#endif
const uint kLocal = 64u;
#ifdef ROWS_PER_WG
shared float g_tree[kLocal * ROWS_PER_WG];
#else
shared float g_tree[kLocal];
#endif
shared int g_tree_int[kLocal];
// (TREE_SHUFFLE needs `#extension GL_KHR_shader_subgroup_basic : enable` and `GL_KHR_shader_subgroup_shuffle_relative` at the top of the including shader, before any other token)

// the sum over the workgroup of one value from each invocation
float tree_sum(float v) {
#ifdef TREE_SHUFFLE
    // the tree's levels in its order: level 32 (lane i += lane i + 32) through shared memory, levels 16, 8, 4, 2, 1 inside the first subgroup (lane i += lane i + h): lane 0 ends with the tree's total
    const uint lane = LANE, sl = SLICE;   // a group of 64 is two subgroups of 32: the lower one finishes the sum
    if (lane >= 32u) g_tree[sl * 32u + (lane - 32u)] = v;
    barrier();
    float a = v;
    if (lane < 32u) {
        a = v + g_tree[sl * 32u + lane];
        a = a + subgroupShuffleDown(a, 16u);
        a = a + subgroupShuffleDown(a, 8u);
        a = a + subgroupShuffleDown(a, 4u);
        a = a + subgroupShuffleDown(a, 2u);
        a = a + subgroupShuffleDown(a, 1u);
        if (lane == 0u) g_tree[sl * 32u] = a;
    }
    barrier();
    const float total = g_tree[sl * 32u];
    barrier();
    return total;
#else
    const uint at = SLICE * kLocal + LANE;
    g_tree[at] = v;
    barrier();
    for (uint half_size = kLocal / 2u; half_size > 0u; half_size >>= 1u) {
        if (LANE < half_size) g_tree[at] += g_tree[at + half_size];
        barrier();
    }
    const float total = g_tree[SLICE * kLocal];
    barrier();
    return total;
#endif
}

#ifdef TOK_PER_WG
#ifdef TOK_INT
shared int g_tree_tok_i[TOK_PER_WG * kLocal];
// the exact integer sums of T values from each invocation: v[t] becomes token t's total in every invocation
void tree_sum_tok_int(inout int v[TOK_PER_WG]) {
    for (uint t = 0u; t < TOK_PER_WG; ++t) g_tree_tok_i[t * kLocal + LANE] = v[t];
    barrier();
    for (uint half_size = kLocal / 2u; half_size > 0u; half_size >>= 1u) {
        for (uint t = 0u; t < TOK_PER_WG; ++t)
            if (LANE < half_size) g_tree_tok_i[t * kLocal + LANE] += g_tree_tok_i[t * kLocal + LANE + half_size];
        barrier();
    }
    for (uint t = 0u; t < TOK_PER_WG; ++t) v[t] = g_tree_tok_i[t * kLocal];
    barrier();
}
#else
shared float g_tree_tok_f[TOK_PER_WG * kLocal];
// the sums of T values from each invocation, each as tree_sum adds one: v[t] becomes token t's total in every invocation
void tree_sum_tok(inout float v[TOK_PER_WG]) {
    for (uint t = 0u; t < TOK_PER_WG; ++t) g_tree_tok_f[t * kLocal + LANE] = v[t];
    barrier();
    for (uint half_size = kLocal / 2u; half_size > 0u; half_size >>= 1u) {
        for (uint t = 0u; t < TOK_PER_WG; ++t)
            if (LANE < half_size) g_tree_tok_f[t * kLocal + LANE] += g_tree_tok_f[t * kLocal + LANE + half_size];
        barrier();
    }
    for (uint t = 0u; t < TOK_PER_WG; ++t) v[t] = g_tree_tok_f[t * kLocal];
    barrier();
}
#endif
#endif

// the largest of them (exact in any order)
float tree_max(float v) {
    g_tree[gl_LocalInvocationID.x] = v;
    barrier();
    for (uint half_size = kLocal / 2u; half_size > 0u; half_size >>= 1u) {
        if (gl_LocalInvocationID.x < half_size) g_tree[gl_LocalInvocationID.x] = max(g_tree[gl_LocalInvocationID.x], g_tree[gl_LocalInvocationID.x + half_size]);
        barrier();
    }
    const float best = g_tree[0];
    barrier();
    return best;
}

// the exact integer sum
int tree_sum_int(int v) {
    g_tree_int[gl_LocalInvocationID.x] = v;
    barrier();
    for (uint half_size = kLocal / 2u; half_size > 0u; half_size >>= 1u) {
        if (gl_LocalInvocationID.x < half_size) g_tree_int[gl_LocalInvocationID.x] += g_tree_int[gl_LocalInvocationID.x + half_size];
        barrier();
    }
    const int total = g_tree_int[0];
    barrier();
    return total;
}
