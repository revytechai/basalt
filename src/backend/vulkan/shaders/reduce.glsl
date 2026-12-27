// reduce.glsl - workgroup sums and maxima that are correct at any subgroup size.
//
// Two ways, one result shape. With subgroup operations (when the device has them and the module is not built with
// REDUCE_SHARED_ONLY), each subgroup reduces its lanes, one lane per subgroup writes its partial to shared memory, and
// every invocation then adds the gl_NumSubgroups partials in order: the count of subgroups is read, never assumed, so
// 4, 8, 32 or 64 lanes all give the same program. The specialization constant kReduceViaShared set to 1 turns that
// path off and runs the shared-memory tree instead, which uses no subgroup operation at all.
#ifndef REDUCE_SHARED_ONLY
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif

layout(constant_id = 0) const uint kReduceViaShared = 0;
const uint kReduceLocal = 256;   // the workgroup size, written in each shader's layout line too
shared float g_scratch[kReduceLocal];

float reduce_add(float v) {
#ifndef REDUCE_SHARED_ONLY
    if (kReduceViaShared == 0u) {
        float partial = subgroupAdd(v);
        if (subgroupElect()) g_scratch[gl_SubgroupID] = partial;
        barrier();
        float total = 0.0;
        for (uint i = 0u; i < gl_NumSubgroups; ++i) total += g_scratch[i];
        barrier();
        return total;
    }
#endif
    g_scratch[gl_LocalInvocationID.x] = v;
    barrier();
    for (uint half_size = kReduceLocal / 2u; half_size > 0u; half_size >>= 1u) {
        if (gl_LocalInvocationID.x < half_size) g_scratch[gl_LocalInvocationID.x] += g_scratch[gl_LocalInvocationID.x + half_size];
        barrier();
    }
    float total = g_scratch[0];
    barrier();
    return total;
}

float reduce_max(float v) {
#ifndef REDUCE_SHARED_ONLY
    if (kReduceViaShared == 0u) {
        float partial = subgroupMax(v);
        if (subgroupElect()) g_scratch[gl_SubgroupID] = partial;
        barrier();
        float best = g_scratch[0];
        for (uint i = 1u; i < gl_NumSubgroups; ++i) best = max(best, g_scratch[i]);
        barrier();
        return best;
    }
#endif
    g_scratch[gl_LocalInvocationID.x] = v;
    barrier();
    for (uint half_size = kReduceLocal / 2u; half_size > 0u; half_size >>= 1u) {
        if (gl_LocalInvocationID.x < half_size)
            g_scratch[gl_LocalInvocationID.x] = max(g_scratch[gl_LocalInvocationID.x], g_scratch[gl_LocalInvocationID.x + half_size]);
        barrier();
    }
    float best = g_scratch[0];
    barrier();
    return best;
}
