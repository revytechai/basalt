// stq_batch.glsl - the lookups the batched STQ-Trellis shaders share: where a pair's expert blob is (its bank, its byte offset in the bank, from the host-built table) and the sizes of a
// PAIR1 blob at the pair's rate. Included after the shader declares `blob_words` (the dispatch's bank), `ids`, `types`, `table`, `groups` and the push block `pc`, whose first fields
// are the ones named here.
//
// A blob is [gate | up | down | suh_g svh_g suh_u svh_u suh_d svh_d]: three trellises of H * F * n / 128 bytes each (n the rate, the halfword count 24 .. 64) and six f16 vectors.
// The dispatch of bank `pc.bank` does only the pairs whose blob is in that bank.
const uint kStqTypeBase = 192u, kStqTypes = 21u;

uint stq_rate(uint type) { return 24u + 2u * (type - kStqTypeBase); }
uint stq_matrix_bytes(uint type) { return (pc.H * pc.F * stq_rate(type)) >> 7u; }

// pair p's blob in this bank: its first byte in the bank binding and its type; false when it is another bank's, or its type or its place in the bank is not one a blob can have
bool stq_locate(uint p, out uint blob, out uint type) {
    const uint e = uint(ids[pc.ids_offset + p]);
    type = uint(types[pc.types_offset + p]);
    blob = 0u;
    if (type < kStqTypeBase || type >= kStqTypeBase + kStqTypes) return false;
    if (uint(table[2u * e]) != pc.bank) return false;
    const uint off = uint(table[2u * e + 1u]);
    const uint bytes = 3u * stq_matrix_bytes(type) + 6u * (pc.H + pc.F);
    if (off > pc.bank_bytes || pc.bank_bytes - off < bytes) return false;
    blob = pc.blob_base + off;
    return true;
}

// the f16 at half-word `idx` of the binding (two a word)
float stq_f16_at(uint idx) { return unpackHalf2x16(blob_words[idx >> 1u])[idx & 1u]; }
