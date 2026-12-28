// dense_two_rows.glsl - the TOK_PER_WG form of the row-scaled dense matvecs (matvec_i8_rows.comp, matvec_fp8_rows.comp): a workgroup takes TWO matrix rows for T tokens, so every load of four
// activation values serves both rows. An invocation adds the products of its words one after the other, a chain a (row, token), and tree_sum_tok adds the 64 chains: the plain form's sums in the
// plain form's order, bit for bit. Two rows and not more: the chains of four leave a GPU's registers, and the kernel becomes several times slower.
// No [[unroll]] on these loops: with it a driver may change the last bits, `precise` or not.
// The including shader gives ROW_WORDS (the buffer of code words), ROWS_AT (its first byte), word_values(word) (the four values) and row_scale(row).
const uint kRowsPerWg = 2u;

void main() {
    const uint blocks = (pc.tokens + TOK_PER_WG - 1u) / TOK_PER_WG;
    const uint gid = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    if (gid >= (pc.rows + kRowsPerWg - 1u) / kRowsPerWg * blocks) return;   // uniform over the workgroup
    const uint pair = gid / blocks, row0 = pair * kRowsPerWg, t0 = (gid - pair * blocks) * TOK_PER_WG, nt = min(uint(TOK_PER_WG), pc.tokens - t0);
    const uint words = pc.k / 4u, base = ROWS_AT >> 2u;
    precise float acc[kRowsPerWg][TOK_PER_WG];
    for (uint r = 0u; r < kRowsPerWg; ++r)
        for (uint t = 0u; t < TOK_PER_WG; ++t) acc[r][t] = 0.0;
    const uint xo = pc.x_offset >> 2u, xs = pc.x_stride >> 2u;
    for (uint i = LANE; i < words; i += kLocal) {
        vec4 v[kRowsPerWg];
        for (uint r = 0u; r < kRowsPerWg; ++r) v[r] = word_values(ROW_WORDS[base + min(row0 + r, pc.rows - 1u) * words + i]);   // past the last row: that row again, and nothing of it is written
        for (uint t = 0u; t < TOK_PER_WG; ++t) {
            if (t >= nt) continue;
            const vec4 xv = x4[xo + (t0 + t) * xs + i];
            for (uint r = 0u; r < kRowsPerWg; ++r) {
                acc[r][t] += v[r].x * xv.x;
                acc[r][t] += v[r].y * xv.y;
                acc[r][t] += v[r].z * xv.z;
                acc[r][t] += v[r].w * xv.w;
            }
        }
    }
    for (uint r = 0u; r < kRowsPerWg; ++r) {
        float sums[TOK_PER_WG];
        for (uint t = 0u; t < TOK_PER_WG; ++t) sums[t] = acc[r][t];
        tree_sum_tok(sums);
        const uint row = row0 + r;
        if (LANE != 0u || row >= pc.rows) continue;
        const float scale = row_scale(row);
        for (uint t = 0u; t < TOK_PER_WG; ++t)
            if (t < nt) y[pc.y_offset + (t0 + t) * pc.y_stride + row] = sums[t] * scale;
    }
}
