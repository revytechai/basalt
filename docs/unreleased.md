# Unreleased

Changes on `main` since [0.12.0](changelog/0.12.0.md), for the next release.

## Documentation

- **Manual pages.** `man/basalt-convert.1` describes the converter, `tools/convert/convert.py`, with `--max-part-gb`,
  `--dry-run` and the size pass. `man/basalt.5` describes the `.basalt` pack format, the expert cache metadata key and the
  warm restart snapshot. CMake installs them under `CMAKE_INSTALL_MANDIR` (default `share/man`).
- **Size check before a long conversion.** [The model file](model-file.md#check-the-sizes-before-a-long-conversion) explains
  the Ergo size pass, `--dry-run` and `--max-part-gb`.
- **MoE expert block cache.** [The design note](architecture/moe-cache.md) explains the blocks, the ranking with aging,
  the hot, warm and cold tiers, and warm restart.

## Build and platform

- **The build writes into its own folder.** A build puts its programs in `<build>/bin` and the server's Python environment
  in `<build>/.venv`, and nothing into the source tree. If you built from source and expect `bin/` and `.venv/` at the top
  of the source tree, either look in the build folder or pass `-DBASALT_BIN_DIR=$PWD/bin` (the layout from before) and
  `-DBASALT_VENV_DIR=<dir>`. A `.venv` you make by hand at the top of the source tree is still taken first. See
  [building](building.md).
- **Programs hold no path of the machine that built them.** The source folder and the Python environment's folder
  are no longer inside `basalt`, `basalt-device` or `basalt-vision` (`basalt-bench` follows in a commit of its own), and the
  name of a C++ source file in a message (`assert`) no longer carries the source folder. The build writes `basalt-build.paths`
  beside its programs instead, and a program reads it only when it belongs to that very folder, is a regular file owned
  by root or by the program's owner and is not writable by group or others; otherwise one warning line says so and the
  program looks beside itself, as an unpacked release does. The file is in no archive, image or install: the Docker image
  now copies the four programs by name, not the folder `build/bin`. The source folder and the Python environment the file
  names are used only when they belong to root or to the program's owner and everyone else cannot write them: a source
  folder of another user (root building from a user's checkout, for one) is no longer used, and the warning line says to
  build as the account that runs the program; a folder the group can write is used and said,
  unless nobody but the owner is in that group.
- **`TMPDIR`.** The temporary folder is `$TMPDIR` when it names an absolute path, with trailing slashes dropped, and `/tmp`
  when it is unset, empty or relative. A `TMPDIR` that names a folder that does not exist or cannot be written is no longer
  replaced by a fallback: the program uses it as given and the first write there reports the error.
- **A build without CUDA, FreeBSD included.** `-DBASALT_CUDA=OFF` makes a `basalt` that needs no NVIDIA library and runs
  Qwen4-35B-A3B on Vulkan. [Building without CUDA](building.md#without-cuda). On FreeBSD the memory
  that may be pinned counts free pages only, not inactive ones, so it is lower than the memory reported as available.
- **A skipped test.** A test that exits with status 77 is reported as skipped, not failed: there is no device, no pack or no
  fixture on this machine. ctest lists it under "Skipped"; a test that fails for another reason is still a failure.

## Converter

- **Ergo size pass before writing.** An Ergo conversion works out the size of its `experts` and `gguf` sections before it
  reads or writes weights, and refuses a section larger than one part of `--max-part-gb`, naming the limit that would hold
  it. `--dry-run` with an Ergo `--checkpoint` runs only this pass.
- **Size pass for every model family.** The pack writer refuses a section larger than one part of `--max-part-gb` before it
  reads any of it when the converter declares the section's size; a section of undeclared size is refused as it is
  written, before the bytes that do not fit, and the dry run lists it as not checked. `--dry-run` runs the converter in a
  size pass that writes nothing (`tools/convert/size_pass.py`). Besides an Inkling 2 GGUF, four cases refuse `--dry-run` with
  an error: a DeepSeek-V4.1, a Mistral 5 or a Muse Glimmer 1.5 `--checkpoint` (no dry run exists for them; the real run
  refuses an oversized section as it reaches it), and `--sections-from` combined with `--checkpoint` (drop `--dry-run` or one of the two). A size pass that
  records no section is refused ("no sections recorded"), not reported as a fit, and an oversized section in a real
  conversion run as a command ends with `convert: section ...` and exit code 1, not a traceback. A design for splitting a
  section across parts (for Hugging Face's 500 GB file limit) is in `tools/convert/SIZE_PASS.md`.
- **Shared builder steps.** The checkpoint converters share staging, tokenizer sections, expert writing, atomic publishing
  and the metadata tables in `tools/convert/pack_build.py`.
- **A finished pack is kept when it can't be published.** Where the output folder's file system has no hard links, the converter now
  gives the pack its name another way, and a failure at the last step leaves the finished pack under its working name, which the
  error names. Before, it was deleted.

## Models

- **Adapters.** A LoRA adapter or a control vector runs beside a model that is in memory, under a model name of its own:
  `{"alias": "Qwen4-agent", "base": "Qwen4", "adapter": "agent.gguf"}`. See [adapters](configuration/adapters.md). An adapter that changes routed
  experts doesn't go with a remote expert worker (`worker-connect`), and a worker takes none.
- **Control vectors are adapters now.** `control-vector`, `control-vector-scaled`, `control-vector-layer-range`, `cvec-mode`, `cvec-dir` and the
  sampling setting `experimental_speed_projection` are gone; a config or command line with one of the flags stops the start. Instead of

  ```json
  "control-vector-scaled": "vector.gguf:0.8", "control-vector-layer-range": [12, 29], "cvec-mode": "project"
  ```

  write in the model's entry

  ```json
  "adapter": { "file": "vector.gguf", "scale": 0.8, "layers": [12, 29], "mode": "project" }
  ```

  or `--adapter vector.gguf,scale=0.8,layers=12-29,mode=project` on the command line. Where requests turned the vector on and off, give it an
  entry of its own with a `base`: the request's model name decides. `cvec-dir single:L`, one layer's direction for all layers, has no successor.
- **Qwen3.6-35B-A3B stays in the releases.** The release archives and the container image run its packs as before. A default build from source
  (`-DBASALT_MODELS=all`) no longer contains it, and its error names the option; `"-DBASALT_MODELS=all;qwen35moe"` builds it too. The model is deprecated,
  and its successor is Qwen4-35B-A3B. Qwen3.6-27B and Qwen3.8-27B are not concerned.

## Backends other than CUDA

- **Vulkan.** Qwen4-35B-A3B runs on a Vulkan driver, without CUDA: `--backend vulkan`, or by itself where CUDA cannot be used. It is
  slower than CUDA, prompts most of all, and has no images and no second card. Tried on an NVIDIA GB10 and on Mesa's CPU driver.
  [What works](backends/vulkan.md).
- **New flags.** `--backend`, `--device`, `--backend-allow-unpaired` and `--list-backends`. On a machine where CUDA works nothing
  changes without them. [Backends](backends.md).
- **Drafting without `--spec`.** The server drafts on Vulkan by itself, up to 4 rows a window, when the device is a GPU and the pack's
  DFlash 2 drafter fits beside the model. `--spec 0` turns it off.
- **A refused token is drawn again with a new draw.** A row a grammar mask or a script's bias refuses is drawn again with the row's own
  number and the bit of what refused it, as on CUDA, so a seeded text changes at a refused token on Vulkan as it did on CUDA.

## Expert worker

- **What a worker reads is checked.** A worker (`expert-worker`) refuses a launch with a layer, an expert or an entry kind it does not
  know or hold, says why to the main process and serves on. Each side of the link holds the other to its window of unread frames, and a
  frame takes memory only as its bytes arrive.
- **Loopback unless you say otherwise.** `worker-listen` takes a loopback address only. `--worker-allow-network`, on the worker's
  command line, lets it take another; a config file that names it as a setting is refused. The link has no authentication and no encryption and belongs on a
  private network only; the worker's start line says so with the address it listens on.
- **A worker waits for a main process that uses it.** It holds several connections at once and serves the first that has it compute
  something; the others are told why they are refused. Silent ones and port scans cost a main process nothing, and one that ends before it used
  the worker does not end it. The worker waits for up to a day. A frame that stops part way is given up after a minute; a connection that has begun its
  first launch and keeps sending the bytes of that one large frame holds the worker for as long as it does. A main process whose connection is lost before
  the worker's hello connects again; before, it could wait ten minutes for a worker that did not know it. [What the link does not
  do](configuration/index.md#the-link-to-an-expert-worker) is written down.
- **Both sides must have the same experts.** The worker and the main process tell each other what their model file records for its experts, and
  refuse to work together when it differs, naming both. Before, only the model's width was compared.
- **EXL3/STQ packs are refused.** A worker does not compute experts in these formats, or experts with formats of their own within a
  layer, correctly. A start with `expert-worker` or `worker-connect` on such a pack stops and names the layer. `worker-connect` with
  `gpu-mode peer` is refused at the start too, no longer after the whole load.

## Expert cache

- **`--diag-tier-vram` and `--diag-tier-frozen` on Qwen4-35B-A3B and Flash-Next.** They act on these models now: the N hottest
  experts of every layer on the card, and no swaps after the load. `--diag-tier-ram` is refused there.
- **Model-neutral expert cache.** The block cache and warm-restart snapshot moved from `src/models/ergo/` to the shared
  `src/moe/` (namespace `basalt::moe`), with tests for Qwen-style and DeepSeek-style layouts. The pack key is now
  `moe.cache_block_bytes`; the loader still reads `ergo.cache_block_bytes` and refuses a pack whose two keys disagree. The
  Ergo converter writes the key.
- **Warm restart.** The expert cache can save its state to a snapshot file and reload it hottest first on the next start. A
  snapshot that does not match the pack is refused, and the cache starts cold.
