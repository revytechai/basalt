# The Vulkan backend

It runs one model, Qwen4-35B-A3B, and needs a Vulkan driver, not CUDA. Every other model is refused by name. How a backend is chosen:
[backends](../backends.md).

**Tried on:** an NVIDIA GB10 (Linux, Arm64), and Mesa's CPU driver lavapipe (FreeBSD, Arm64 and x86-64). No other device was tried yet.

**Speed:** slower than CUDA, prompts most of all. Where CUDA works, use CUDA.

## Building

It is built when the Vulkan headers and `glslc` are found; `-DBASALT_VULKAN=OFF` leaves it out. The Vulkan loader is opened when the program runs, so the
program also starts where there is none. [Building without CUDA](../building.md#without-cuda).

## Memory

The start chooses the placement from the free memory and prints it in one line (`sizing: ...`). In this order it places the context, the model's layers, the
experts, and last the length of a prompt chunk.

- 544 MiB of the device stay free (`--vram-reserve-mib`), 300 MiB on a card that would otherwise be too small.
- Every expert is also kept in RAM. Experts that do not fit on the card run on the CPU; the start warns, because on NVIDIA's driver that placement does not
  give the same text every time yet.
- Layers that do not fit are streamed from RAM.
- `--max-context` and `--expert-cache N` are kept as given, or the start is refused with the numbers. Without `--max-context` the context is 8,192 positions,
  and fewer where the memory is short, down to 2,052.

## What works, and what differs from CUDA

| Feature | On Vulkan |
| --- | --- |
| Requests at once (`--max-running`) | up to 8 (CUDA: 64). They take turns, so together they are as fast as one. |
| Cache formats (`--kv`) | `fp16` and `int8` |
| Prompt cache, conversation cache | as on CUDA |
| Prompt chunk (`--prefill`) | 16 to 2,048 rows; 512 asked for on a GPU, 16 on a CPU driver |
| Speculation in the server (`--spec`) | up to 16 rows, with the pack's DFlash 2 drafter and drafts from earlier text. Without `--spec`, up to 4 rows when the drafter fits beside the model. With several requests the first uses the drafter, the others draft from earlier text. |
| Grammar, tool calls, logprobs, scoring | as on CUDA |
| Sampling | the same settings and the same random numbers for a seed. The text may still differ from CUDA's, since the logits are not the same to the last bit. `top_k` 0 or above 64 sorts the whole row on the CPU, which is slower. |
| `--gpu-plan` | names the device; its memory section is empty |

**Not there:** images and video, several cards, expert workers, adapters, YaRN and other rope scaling, `--route-*`, relaxed drafting, `--kv-resident` and
`--kv-disk`, the `nvfp4`, `k8v4` and `k8v5` caches, other drafters than DFlash 2, drafts without the server, and the CUDA path's dumps and diagnostics.

A flag that would change the text or write something is refused with exit code 2 when the backend cannot do it. A flag that only concerns speed or reports of
the CUDA path is taken and named in one line. [`data/vulkan-flags.toml`](../../data/vulkan-flags.toml) has the class of every flag.

When the driver reports a lost device, the running request fails, the engine ends, and the server starts a new one for the next request.

## For developers

- **Coverage:** `data/vulkan-coverage.tsv` is the matrix of what this backend reaches of the CUDA surface; [the guide](../architecture/vulkan-coverage.md) says how to add a row and a red test.
- **Where:** `src/backend/vulkan`, its shaders in `shaders/`, the model in `src/models/qwen4a3b`.
- **Tests** run on lavapipe (`ctest -L vulkan-lavapipe`; `-DBASALT_LAVAPIPE_ICD=FILE` names the driver) and on a GPU (`-L vulkan-gpu`).
- **Shaders** use no 64-bit floats, work at any subgroup size and need no cooperative matrices. The kernels that use them are optional and off; `model_run` switches them on.
- **Waits** end with an error after 10 seconds on a GPU and 600 on a CPU driver. After a lost device every call fails.
- **Large tensors:** a weight matrix or embedding table above `maxStorageBufferRange` is read in parts; any other tensor above it is refused.
- **Pipelines** are cached in the user's cache directory, one file a driver. A damaged file is ignored.

An array or matrix that a loop index chooses leaves the registers, and the kernel becomes many times slower while its results stay right (15 times, measured
on a GB10). Look at every new kernel: `model_run PACK ... --pipeline-stats` prints the driver's figures, and `tools/pipeline_stats.py LOG` marks the kernels
that use local memory or a stack. Lavapipe reports no such figures.
