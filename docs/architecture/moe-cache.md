# MoE expert block cache

A Mixture-of-Experts (MoE) model has many "expert" weight blocks in each layer, and sends each token to only a few of them
(the router picks them). A very large MoE model, such as Amazon Ergo, is bigger than the memory of one machine, so its experts
must be read from disk as they are needed. The expert block cache keeps the most useful expert weights in memory, so the disk
is read less often.

The code for Ergo is in `src/models/ergo/`: `expert_cache.hpp` (the cache), `pack.hpp` and `pack.cpp` (the pack loader),
`q2.hpp` and `q2_pack.cpp` (the 2-bit copies) and `cache_snapshot.hpp` (warm restart). The engine does not yet run Ergo as a
served model, so none of this has a command-line option yet.

## Blocks, not whole experts

The cache tracks and places fixed-size **blocks** of an expert's weights, not whole experts. For Ergo a block is 69,632 bytes
(17 pages of 4 KiB): 16 rows of an expert's up projection or 32 rows of its down projection, in MXFP4 (a 4-bit weight format
with one power-of-two scale per 32 values; that scale format is called E8M0). A block is one contiguous read that starts on a 4 KiB boundary.

The block size is fixed in the pack when it is written, under the metadata key `ergo.cache_block_bytes`, and is the same on
every machine. It is never tuned per system. The loader refuses a pack whose value is not this build's fixed block size, and its message says to re-pack the experts for this block size.
No tool writes this key yet, so a pack whose key differs cannot use the block cache with this build. A pack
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
| Warm | a smaller 2-bit copy | the next blocks by count, as many as fit in the warm tier's slots (`low_slots`) |
| Cold | nothing; read from the pack on disk | the rest |

Pinned blocks (blocks the code marks to keep) always stay hot, outside the slots. The cache decides placement only; it moves no bytes itself.

The 2-bit copies come from a separate copy pass (the library function `write_q2_copy`; there is no command for it yet) that reads the pack and writes one file beside it (see the manual page `basalt(5)`, file `man/basalt.5`). The first 2-bit format (Q2: 9 bytes per 32 values, one power-of-two scale byte per 32) lost
too much accuracy on real Ergo experts, and a selectable replacement is being built.

## Warm restart

On a clean shutdown the cache can save a snapshot of its state beside the pack: each tracked block's key, count, last use and
tier (not whether it was pinned; pins come from the code), the cache clock (the step counter the aging uses) and decay setting, the pack's id and the block size. The file format (magic `ERGOSNP2`) is described in the manual page `basalt(5)`, file `man/basalt.5`. It is written to a temporary file and renamed into place, so a crash leaves the previous
snapshot whole.

On the next start, a snapshot that matches the pack restores the counts and lists the blocks to reload hottest first: the blocks the code has pinned, then hot blocks, then warm blocks, each by count and then by recency. A snapshot that is missing, damaged, or taken on
another pack, decay setting or block size is refused with a reason, and the cache starts cold.

## Measuring

Report speed cold, warm and after a warm restart, with the hit rate of each tier, the disk bytes read per token, and the
routing skew (how unevenly tokens pick the experts).
