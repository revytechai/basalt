# MoE expert block cache

A Mixture-of-Experts (MoE) model has many "expert" weight blocks in each layer, and sends each token to only a few of them
(the router picks them). A very large MoE model, such as Amazon Ergo, is bigger than the memory of one machine, so its experts
must be read from disk as they are needed. The expert block cache keeps the most useful expert weights in memory, so the disk
is read less often.

The cache is model-neutral and lives in `src/moe/` (namespace `basalt::moe`): `block_cache.hpp` (the expert layout, the
block ranking and the tiers) and `cache_snapshot.hpp` (warm restart). Any MoE model describes its experts with an
`ExpertLayout` (layers, experts per layer, blocks per expert, block size); a model pins its shared experts with `pin()`; the tests cover a Qwen-style and a
DeepSeek-style layout as well as Ergo. Ergo is one user: its code in `src/models/ergo/` is `pack.hpp` and `pack.cpp` (the
pack loader) and `warm_pack.hpp` and `warm_pack.cpp` (the warm copies, in any format of `src/moe/warm_format.hpp`); `expert_cache.hpp` and `cache_snapshot.hpp` there only
forward to `src/moe/`. The engine does not yet run Ergo as a
served model, so none of this has a command-line option yet.

## Blocks, not whole experts

The cache tracks and places fixed-size **blocks** of an expert's weights, not whole experts. For Ergo a block is 69,632 bytes
(17 pages of 4 KiB): 16 rows of an expert's up projection or 32 rows of its down projection, in MXFP4 (a 4-bit weight format
with one power-of-two scale per 32 values; that scale format is called E8M0). A block is one contiguous read that starts on a 4 KiB boundary.

The block size is fixed in the pack when it is written, under the metadata key `moe.cache_block_bytes` (the same key for every model; the
loader still reads the older `ergo.cache_block_bytes`, and refuses a pack whose two keys disagree), and is the same on
every machine. It is never tuned per system. The loader refuses a pack whose value is not this build's fixed block size, and its message says to re-pack the experts for this block size.
The Ergo converter writes the key when every expert's weight rows fill whole blocks exactly (16 up-projection rows or 32
down-projection rows per block, as Ergo's do); otherwise it prints a notice and writes no key. A pack
without the key is served by whole experts only.

## Ranking: least frequently used, with aging

Each block keeps a use count. Routing adds to the count, weighted by the routing weight and, when known, by how much the
block's rows contributed. Every so often (the decay setting, a number of decode steps chosen in code when the cache is built) all counts are halved, so a block that was hot once and then went
quiet loses its place. This is least-frequently-used (LFU) with aging.

## Tiers

`rebalance()` ranks the blocks by count and places them:

| Tier | What is kept in memory | Which blocks |
| --- | --- | --- |
| Hot | the full MXFP4 weights | the top blocks by count, as many as fit in the hot tier's slots (`full_slots`) |
| Warm | a smaller copy in the pack's warm format (`moe.warm_format`) | the next blocks by count, as many as fit in the warm tier's slots (`low_slots`) |
| Cold | nothing; read from the pack on disk | the rest |

Pinned blocks (blocks the code marks to keep) always stay hot, outside the slots. The cache decides placement only; it moves no bytes itself.

The warm copies come from a separate copy pass (the library function `write_warm_copy`; there is no command for it yet) that reads the pack and writes one file beside it (see the manual page `basalt(5)`, file `man/basalt.5`). The format is selectable per pack under the key `moe.warm_format` (a name reads as bits per weight, `a` for a zero point per group, `g32` for groups of 32, `fp8` for an 8-bit float group scale, `o0.5` for 0.5% FP16 outliers per row): `q2a-g32-fp8` (2-bit with a zero point, 10 bytes per 32 weights, the recommended one; the converter records the key with `--warm-format NAME`, see `basalt-convert(1)`, and writes no key without it), `q2a-g32-fp8-o0.5` (plus FP16 outliers), `q3a-g32-fp8` (3-bit, 14 bytes per 32) or `none`. The loader refuses any other value. A pack without the key has no warm tier unless the copy pass is asked for a format: lower precision is opt-in, never assumed for a pack written before the key existed. `warm_expert_forward` runs an expert straight from its warm rows, through the same `ref::expert_forward_any` code as the MXFP4 forward.

On real Ergo experts (layers 1, 32 and 63, 12 tokens), comparing each expert's output, and the MoE branch's, from the warm rows against the same from the MXFP4 rows on the same inputs (cosine similarity, 1.0 is identical), `q2a-g32-fp8` kept a cosine of 0.95 to 0.96 per expert and 0.97 to 0.99 for the MoE branch, against MXFP4; `q3a-g32-fp8` kept 0.99 and 0.997; `q2a-g32-fp8-o0.5` added only about 0.001 over `q2a-g32-fp8`. The first 2-bit format (Q2: 9 bytes per 32, one power-of-two scale) kept only 0.42 to 0.75. It is retired, and no writer produces it any more. Its GPU dequant code in `kernels/ops.cu` stays only until a GPU kernel for the warm formats replaces it.

## Warm restart

On a clean shutdown the cache can save a snapshot of its state beside the pack: each tracked block's key, count, last use and
tier (not whether it was pinned; pins come from the code), the cache clock (the step counter the aging uses) and decay setting, the source-pack identity and the block size. The file format (magic `ERGOSNP3`) is described in the manual page `basalt(5)`, file `man/basalt.5`. It is written to a temporary file and renamed into place, so a crash leaves the previous
snapshot whole.

On the next start, a snapshot that matches the pack restores the counts and lists the blocks to reload hottest first: the blocks the code has pinned, then hot blocks, then warm blocks, each by count and then by recency. A snapshot that is missing, damaged, or taken on
another pack, decay setting or block size is refused with a reason, and the cache starts cold. A snapshot with no identity (an older `ERGOSNP2` file) is always refused.

## Source-pack identity

A warm copy and a snapshot are only good for the exact model files they were made from: an updated model can keep every name and shape and change every weight. Both carry the source-pack identity from `src/moe/pack_identity.hpp` (any model): a SHA-256 over the pack's sections sorted by name, each name with the SHA-256 the section table records, plus the size of all the pack's files, the cache block size and the warm format. A pack name or id alone is not enough. The digests are already in the table, so the identity reads no weights; it is only as true as the table, which the converter writes from the bytes it writes (a pack edited in place without its table is not caught: re-convert instead). `pack_identity_of` (`src/moe/pack_identity_file.hpp`) builds it from an open pack. A pack with no recorded digest for a section has no identity, so nothing is warmed from it.

The loading rule is `open_warm_tier` (the engine does not serve Ergo yet, so no startup calls it today); it uses the warm copy only when its header, identity included, is the one this pack would get and its size adds up; otherwise it runs with no warm tier and logs why, saying the copy must be rebuilt. A snapshot whose identity differs starts the cache cold, with the reason logged. The snapshot is bound to the warm format and block size on purpose (one identity for both files): changing `moe.warm_format` changes the hit pattern the snapshot recorded, so the next start is cold once. The writer never writes a snapshot without an identity. A snapshot or warm copy from a newer build is refused with a "newer build" reason (and the warm copy is not to be rebuilt from the older build), an older one with an "older" reason.

## Measuring

Report speed cold, warm and after a warm restart, with the hit rate of each tier, the disk bytes read per token, and the
routing skew (how unevenly tokens pick the experts).
