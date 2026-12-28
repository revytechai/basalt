// moe_experts_common.glsl - the tables, the guards and the output of the coded expert kernels (moe_experts_mma.comp), the ones of moe_gate_up_grouped.comp and moe_down_grouped.comp: the same
// push block and the same buffers, with the activation as codes and scales (moe_code.comp). DOWN 0: gate and up in one dispatch and SwiGLU, h[pair][row]; DOWN 1: down, y[dst of the pair][row].
//
// WHICH VALUE HAS WHICH TYPE. fp16 only: the two inputs of a matrix product,
//   weight x block scale   E2M1 x UE4M3, at most 6 significant bits, 0 or 0.00098 to 2688 for ANY NVFP4 code: exact and normal in fp16;
//   activation code        an integer of -127 to 127: exact in fp16.
// f32: every product's accumulator and result, every sum, the activations' block scales, the matrices' tail scales, SwiGLU and the output. No sum is made in fp16.
#if DOWN
#define MATS 1u
#else
#define MATS 2u
#endif
layout(std430, binding = 1) readonly buffer Ids { int ids[]; };
layout(std430, binding = 3) buffer Out { float o[]; };
layout(std430, binding = 4) readonly buffer Table { int table[]; };
layout(std430, binding = 5) readonly buffer Groups { int groups[]; };
layout(push_constant) uniform Push {
    uint blob_base, blob_bytes, n_blobs, ids_offset, act_offset, out_offset, n_in, n_rows, act_div, row_bytes, up_off, tail_off;
    float limit;
    uint bank, bank_bytes, n_banks, groups_offset, n_groups, act_rows, out_rows;
} pc;

const uint kGroupSkip = 0u, kGroupRun = 1u, kGroupNan = 2u;

// What this dispatch does with a room of the groups table: nothing (an empty room, or another bank's group), its rows, or NaN for them (an expert outside the blobs, a bank outside the banks - bank
// 0's dispatch writes that one, once - or a blob not wholly inside its bank), as the grouped shaders decide it. `blob` is the byte the expert's blob starts at.
uint read_group(uint room, out uint first, out uint count, out uint blob) {
    first = uint(groups[pc.groups_offset + 2u * room]);
    count = uint(groups[pc.groups_offset + 2u * room + 1u]);
    blob = 0u;
    if (count == 0u) return kGroupSkip;
    if (first >= pc.act_rows || count > pc.act_rows - first) return kGroupSkip;   // no pairs of this call: nothing of them can be written
    const uint e = uint(ids[pc.ids_offset + first]);
    if (count > kGroupPairs) return pc.bank == 0u ? kGroupNan : kGroupSkip;       // a group wider than the kernel takes: said in the results, never cut short
    if (e >= pc.n_blobs) return kGroupNan;
    const uint bank_of = uint(table[2u * e]);
    if (bank_of >= pc.n_banks) return pc.bank == 0u ? kGroupNan : kGroupSkip;
    if (bank_of != pc.bank) return kGroupSkip;
    const uint off = uint(table[2u * e + 1u]);
    if (off > pc.bank_bytes || pc.bank_bytes - off < pc.blob_bytes) return kGroupNan;
    blob = pc.blob_base + off;
    return kGroupRun;
}

void put(uint pair, uint row, float v) {
#if DOWN
    const uint dst = uint(groups[pc.groups_offset + 2u * pc.n_groups + 2u * pair + 1u]);
    if (dst < pc.out_rows) o[pc.out_offset + dst * pc.n_rows + row] = v;
#else
    o[pc.out_offset + pair * pc.n_rows + row] = v;
#endif
}

// one output of one pair from its finished sums (gate and up, or down alone in `a`)
void emit(uint pair, uint row, float a, float b, vec3 tail) {
#if DOWN
    put(pair, row, a * tail.z);
#else
    float gp = a * tail.x, up = b * tail.y;
    if (pc.limit > 0.0) {
        gp = min(gp, pc.limit);
        up = max(min(up, pc.limit), -pc.limit);
    }
    put(pair, row, gp / (1.0 + exp(-gp)) * up);
#endif
}
