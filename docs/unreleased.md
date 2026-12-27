# Unreleased

Changes on `main` since [0.11.0](changelog/0.11.0.md), for the next release.

## Documentation

- **Manual pages.** `man/basalt-convert.1` describes the converter, `tools/convert/convert.py`, with `--max-part-gb`,
  `--dry-run` and the size pass. `man/basalt.5` describes the `.basalt` pack format, the expert cache metadata key and the
  warm restart snapshot. CMake installs them under `CMAKE_INSTALL_MANDIR` (default `share/man`).
- **Size check before a long conversion.** [The model file](model-file.md#check-the-sizes-before-a-long-conversion) explains
  the Ergo size pass, `--dry-run` and `--max-part-gb`.
- **MoE expert block cache.** [The design note](architecture/moe-cache.md) explains the blocks, the ranking with aging,
  the hot, warm and cold tiers, and warm restart.

## Converter

- **Ergo size pass before writing.** An Ergo conversion works out the size of its `experts` and `gguf` sections before it
  reads or writes weights, and refuses a section larger than one part of `--max-part-gb`, naming the limit that would hold
  it. `--dry-run` with an Ergo `--checkpoint` runs only this pass ([pull request 37](https://github.com/revytechai/basalt/pull/37): the Ergo size pass).
- **Size pass for every model family.** The pack writer refuses a section larger than one part of `--max-part-gb` before it
  reads any of it when the converter declares the section's size; a section of undeclared size is refused as it is
  written, before the bytes that do not fit, and the dry run lists it as not checked. `--dry-run` runs the converter in a
  size pass that writes nothing (`tools/convert/size_pass.py`). Besides an Inkling 2 GGUF, two cases refuse `--dry-run` with
  an error: a DeepSeek-V4.1 `--checkpoint` (no dry run exists; the real run refuses an oversized section as it reaches
  it), and `--sections-from` combined with `--checkpoint` (drop `--dry-run` or one of the two). A size pass that
  records no section is refused ("no sections recorded"), not reported as a fit, and an oversized section in a real
  conversion run as a command ends with `convert: section ...` and exit code 1, not a traceback. A design for splitting a
  section across parts (for Hugging Face's 500 GB file limit) is in `tools/convert/SIZE_PASS.md`.
- **Shared builder steps.** The checkpoint converters share staging, tokenizer sections, expert writing, atomic publishing
  and the metadata tables in `tools/convert/pack_build.py` ([pull request 39](https://github.com/revytechai/basalt/pull/39): shared builder steps).

## Expert worker

- **What a worker reads is checked.** A worker (`expert-worker`) refuses a launch with a layer, an expert or an entry kind it does not
  know or hold, says why to the main process and serves on. Each side of the link holds the other to its window of unread frames, and a
  frame takes memory only as its bytes arrive.
- **Loopback unless you say otherwise.** `worker-listen` takes a loopback address only. `--worker-allow-network`, on the worker's
  command line, lets it take another; a config file that names it as a setting is refused. The link has no authentication and no encryption and belongs on a
  private network only; the worker's start line says so with the address it listens on.
- **A worker waits for a main process that uses it.** A connection that does not take the worker's first message, or ends before it had the
  worker compute anything, is closed and the next one is waited for; before, it held the worker for a day or ended it. A frame that stops part way is given
  up after a minute. [What the link does not do](configuration/index.md#the-link-to-an-expert-worker) is written down.
- **EXL3/STQ packs are refused.** A worker does not compute experts in these formats, or experts with formats of their own within a
  layer, correctly. A start with `expert-worker` or `worker-connect` on such a pack stops and names the layer. `worker-connect` with
  `gpu-mode peer` is refused at the start too, no longer after the whole load.

## Expert cache

- **Model-neutral expert cache.** The block cache and warm-restart snapshot moved from `src/models/ergo/` to the shared
  `src/moe/` (namespace `basalt::moe`), with tests for Qwen-style and DeepSeek-style layouts. The pack key is now
  `moe.cache_block_bytes`; the loader still reads `ergo.cache_block_bytes` and refuses a pack whose two keys disagree. The
  Ergo converter writes the key.
- **Warm restart.** The expert cache can save its state to a snapshot file and reload it hottest first on the next start. A
  snapshot that does not match the pack is refused, and the cache starts cold ([pull request 38](https://github.com/revytechai/basalt/pull/38): warm restart).
