# The Vulkan backend

What every backend has in common, and how one is chosen: [backends](../backends.md).

It has run on an NVIDIA GB10 (Linux, Arm64) and on Mesa's CPU implementation (FreeBSD, Arm64 and x86-64). The table of vendors has rows for others too; no other device was tried yet.

The Vulkan backend (`src/backend/vulkan`) is built where the Vulkan headers and `glslc` are found (`-DBASALT_VULKAN=OFF` builds
nothing of it); it opens the loader library at run time, so a machine without one only reports why. It fills all eight ops:
`scale`, `add`, `mul`, `silu`, `rms_norm_rows` and `softmax_rows` on f32, and `matvec` and `matmul` with f32 or f16 inputs and
f32 accumulation (a plain 64 by 64 tiled kernel; f16 is read as packed words, so it needs no storage-16 feature). One buffer
binding is at most `maxStorageBufferRange` (128 MiB on lavapipe); a weight matrix above it is still one buffer (up to
`maxBufferSize` and `maxMemoryAllocationSize`) and `matmul` and `matvec` bind it as windows of whole rows. Its tests run on lavapipe, the CPU driver
(`BASALT_LAVAPIPE_ICD` names its ICD file; the tests skip with the driver's words when there is none).

| Rule of the Vulkan shaders | How it is held |
| --- | --- |
| Correct at any subgroup size: a reduction sums the subgroups' partials through shared memory, reading the subgroup count | the parity tests run with subgroup operations, with the shared-memory path forced by a specialization constant, and with the module that has no subgroup operation in it |
| `sync` waits on fences with a timeout (10 s); a timeout and a lost device are named errors, and a lost device refuses every later call | `vulkan_sync_test` over a stubbed fence result; a source rule keeps whole-queue waits out |
| Memory is suballocated: a few large blocks per memory type (16, 64, then 256 MiB), buffers cut from them | `vulkan_memory_test`: 10,000 small buffers take 2 allocations; a buffer above `maxBufferSize` or `maxMemoryAllocationSize` is refused with the limits named |
| Bit-exact ops (`add`, `mul`, `scale`) use `precise` | a source rule, and parity against the host over 100,003 elements |
| No f64 in a shader | a source rule |
| The instance's application and engine names come from one constant | a source rule |
| No array of cooperative matrices, and no matrix or large array chosen by a loop index: named variables and an unrolled body instead | the driver's statistics of every new kernel are looked at, `Local Memory Size` and `Stack Size` both none ([below](#what-the-driver-made-of-a-kernel)) |

### What the driver made of a kernel

A matrix or a large array that a loop index chooses cannot stay in registers. The driver then puts it in each thread's local memory:
the results stay right and the kernel becomes many times slower (a factor of 15 measured on a GB10). Only the driver's statistics
show it, so they are part of adding a kernel:

1. `model_run PACK ... --pipeline-stats` prints one line on stderr for each pipeline when it is made: the kernel, its specialization
   constants and the statistics under the driver's own names. It covers the kernels that run uses, so choose options that run the new one.
   It needs `VK_KHR_pipeline_executable_properties`; without it one line says so (lavapipe does not have it). It adds no command to
   any queue, and off, the default, it asks the driver nothing.
2. `python3 tools/pipeline_stats.py LOG --profile FILE` sorts the lines by local memory and puts each kernel's share of the time beside
   it, from the output of a `--profile` or `--window-profile` run. It marks every kernel with local memory or a stack and then ends with
   status 1. The NVIDIA driver adds 0x1000000000 to its `Local Memory Size`: 68719476736 is none, 68719476896 is 160 bytes a thread.

## Qwen4-35B-A3B on the Vulkan backend

`basalt generate` and `basalt --serve` (so `basalt-bench` and the quality suite, which start the engine through `--serve`) run the Qwen4-35B-A3B NVFP4 pack on
the Vulkan backend: `--backend vulkan`, or `--backend auto` when CUDA is not usable (the start line says it fell back and why). The model is
`models::qwen4a3b::VulkanModel`; the program starts it through `model/op_start.hpp` and serves it through one `OpSession` (`model/op_session.hpp`), the
`ModelSession` of any model that implements `backend::OpModel`. A second model on the backends adds its `OpModel` and one `register_op_model` line; generate, serve, the bench and
the quality suite need nothing more. With `--backend cuda` (or auto choosing CUDA) the start is the CUDA adapter's, unchanged.

Where the experts, the layers and the context sit is chosen at the start from what the card and the RAM have free (`models/qwen4a3b/auto_size.hpp`), and one line says the
choice (`sizing: ...`). The model may take the driver's free figure (VK_EXT_memory_budget; without it the heap less what this process holds and a tenth of the heap) less a
reserve of 544 MiB, the CUDA engine's for this model. It spends that on the context first (down to 1024 positions when `--max-context` is not given), then on keeping every layer
resident (else a ring streams the rest), then on experts, up to all 256 of every layer. A card that holds all of it gets all of it, as before (the GB10 does). Every expert is in RAM
whatever sits on the card, so RAM that cannot hold them is refused with the numbers, as is a card with no room for the smallest plan (no expert on the card, the layers through a ring,
1024 positions). `--expert-cache N` and `--max-context N` are kept as given: when they do not fit the start is refused, naming the setting that would. The experts left to the host run
on the host, which is said at the start as a warning (that placement is not yet repeatable on NVIDIA's Vulkan). A sampled request draws with the backends' reference sampler over the window's logits
(`backend/sampler_reference.hpp`, Philox at the request's seed and the window's draw number), the stream of the engine's GPU sampler.

What differs from CUDA, one row each (the rows of the feature-parity matrix):

| Feature | On the Vulkan backend |
| --- | --- |
| Slots | `--max-running N`, 1 without it as on CUDA, at most 8 (CUDA: 64). The requests take turns, a window each, so together they are as fast as one request alone and each gets its share; CUDA runs them in one pass over the weights, which is faster. Each has a cache of `--max-context` positions of its own, allocated at the start; a number that does not fit the memory is refused with the number that does. Beside running requests a prompt is read in parts of about a second, and the others' windows run between them. The pack's drafter works for the first slot alone. A device failure ends the engine for every request, as on CUDA |
| Prefix reuse, conversation cache, checkpoints | as on CUDA, with its flags and defaults: `--prompt-cache` 6 checkpoints from a `--checkpoint-pool-mib` 4096 pool, `--prompt-cache-root` 2048, `--prompt-cache-every` 0 (off), `--conversation-cache-mib` 0 (off: a one-slot server still keeps the one outgoing conversation in RAM). A checkpoint of Qwen4-35B-A3B is 66 MB of host RAM; a parked conversation is that and about 21 KiB a position in fp16, 12 KiB in int8. Not there: cells copied straight from slot to slot (they go through the conversation cache, where it is on), a park streamed from the session to the disk tier without an image in RAM, buffers prepared for a park (`--conversation-cache-prefault-mib`). A parked conversation of another KV format (a server started with another `--kv` since) is refused and its prompt read again |
| KV formats | fp16 (the default) and `--kv int8`: codes with an f16 scale per 64 values, as CUDA's int8, half the cache (the K and V pools in 1 byte a value, plus 2 bytes of scale per 64 values); nvfp4, k8v4 and k8v5 are refused by name |
| Context | `--max-context` as asked, rounded down to a multiple of 4 (default 8192, as CUDA's): the cache is allocated whole at the start, about 20 KiB a position in fp16 over the 10 attention layers (8192: 160 MiB; 131072, the bench's deepest prefill: 2.5 GiB), and a context the device cannot place is refused at the start by name (the banks the binding range needs, the indexer's pooled keys, the memory). Not yet run on a real pack beyond a few thousand positions |
| Speculation, drafts, multi-token windows | `--spec N` (2 to 16) gives the server verify windows of up to N rows, drafted by the pack's DFlash 2 drafter (up to 7 drafts a round) and from earlier text (`--suffix-draft`); the rows whose drafts are not confirmed are taken back, and the text is the one without drafts. The window's size follows the measured time of each size and the chance the drafter states for each draft, and where rounds without drafts come faster the drafter rests. Undoing a window keeps about 103 MB on the device; the drafter takes about 0.6 GiB more, which the start plans for. Without `--spec` the start drafts on its own where the device is a GPU, the pack's DFlash 2 drafter runs here and the card holds the drafter beside the model without changing the placement (the same experts on the card, the same resident layers, no fewer positions and no shorter prompt chunk): the windows are then of up to 4 rows, as with `--spec 4`, where CUDA turns speculation on for a pack with a drafter. Where one of those does not hold, the start is as before (one row a window) and the line at the start says which condition failed. `--spec N` is the user's own, 0 and 1 included. A pack's drafter of another kind (the MTP head, DMTP, a DFlash 2 drafter over the streams' mean, `meta.dflash2.mean_layers`) does not run here yet: the start names it in a warning and drafts by lookup alone, and refuses it where `--drafter` asks for it. Not there either: drafts in `basalt generate` |
| Images and video (`--vision`) | refused by name |
| Sampling | the engine's chain: greedy is the device's pick; sampled draws with the reference sampler over the window's logits (Philox, the engine's stream): any top_k (above 64 or 0 the whole row is sorted on the host, slower per token), top_p, min_p, min_keep, penalties over the history the server passes, top_a, tfs, typical, xtc, dynamic temperature and smoothing on the narrow list (top_k 1 to 64; with the whole row the engine's wide path has them not either), the thinking temperature until the closing tag, the server's logit bias and its masked redraw (grammar, tool calls). Refused by name: a request's own device-pointer arrays (`SamplerParams::logit_bias`, `allow_mask`), drawn drafts |
| Several cards, `--gpu`, `--gpu-mode`, the CUDA flags | not used: the device is the backend's (`--device`) |
| Prompt | batched in layer passes of up to 512 rows on a GPU, of 16 on a driver that computes on the CPU. `--prefill N` (or `auto`) asks for another number, up to 2,048 rows: the start takes as many as the memory left by the context, the layers and the experts holds, doubling from 16, and its line says how many and why not more. The first passes after a start are short, 16 rows and then twice as many each time while a pass takes no more than a second; one that takes more than four halves the next, so a slow GPU never makes a pass that outlives the wait for it (`--reproducible`: always the full length). The results are the same for any length. A client that goes away ends the read at the pass it is in (about 0.24 s on a GB10 with 16 rows), or, in a pass of more than 64 rows, within two layers of it, and the same prompt again goes on from the last checkpoint before that, as on CUDA. With several slots (`--max-running`) a long read gives way to a much shorter request at the end of its part, about a second, and goes on from there afterwards; with one slot the shorter request waits, as with CUDA's Qwen4 |
| A device lost during a request (`VK_ERROR_DEVICE_LOST`) | as a failed device on CUDA: the request that runs fails with the engine's reason, the log names the call, the engine ends with code 1, and the server starts a new one for the next request |
| Logprobs (`row_logprobs`), `copy_logits` of any row of the last window | served from the raw logits of the last window (the pick's log probability, the row's likeliest tokens, up to 64); a greedy one-token window downloads its logits then |
| Scoring windows (`ppl=`, `score=`: the quality suite and the KLD gate) | served: a window of up to 16 rows (`max_verify_window`) runs in one layer pass with every row's logits and pick, all rows kept |
| `--gpu-plan` (the dry run the bench, the quality suite and the server ask first) | answered from the chosen backend's device with no CUDA call, so it works with CUDA absent or hidden (`basalt-bench` passes `--backend` to the probe); the KV list is fp16, `cards` is the backend's device, `memory` is null with a reason: the memory of a backend start is reported by the start |
| Context end | `--max-context` is clamped to the cache (the loaded model reports its own context, as CUDA models that size it do): generate and serve stop there, and a window or prompt past it is a named error with the session still serving the next request |

### Flags on a start on another backend

Every flag of the engine that Qwen4 takes is in one of three classes for a start on a backend other than CUDA (`data/vulkan-flags.toml`, checked against `data/flags.toml` by
`tools/flags/gen.py --check`, so a new flag nobody classified fails the lint):

- **honoured**: the model, the prompt and the sampling flags, `--max-context`, `--expert-cache`, `--backend`, `--device`, `--grammar`, the quality gate's `--ppl-base` and `--ppl-out`,
  `--kv fp16` and `--kv int8` and `--gpu` of one device.
- **harmless**: no effect on the text, one notice line each says why (no conversation cache, the experts placed by this backend, one token a window, the prompt pass size,
  the CUDA path's timing reports).
- **refused by name, exit 2**: what would change the text or silently write nothing: the rope scaling and yarn flags, `--route-*`, `--adapter`, `--relaxed-drafting`,
  KV streaming (`--kv-resident`, `--kv-disk`), images, several cards and expert workers, the dumps and diagnostics, `--kv` other than fp16, `--gpu` of several cards.

`--backend auto` follows the same table: when auto chose this backend because CUDA is not usable, a refused flag stops the start and the line says so ("--backend auto chose it
because CUDA is ..., give the flag where CUDA runs, or drop it"), so a fallback never gives another result silently. A refused flag is not parity: each is a missing row of the
feature-parity matrix.

## Op coverage

| Op | cuda | vulkan |
| --- | --- | --- |
| `scale`, `add`, `mul`, `silu` | f32 | f32 (`add`, `mul`, `scale` bit-exact) |
| `rms_norm_rows` | f32 | f32 |
| `softmax_rows` | not filled | f32 |
| `matmul` | f32 and f16 through cuBLAS | f32 and f16, each operand either; an operand above one binding in windows |
| `matvec` | not filled | f32 and f16 weights, in windows |
| `rope` | not filled | f32, NEOX or interleaved pairs, partial rotation, none/linear/YaRN scaling from a host-built table |
| `kv_write`, `attention` | not filled | f16 KV cache; causal grouped-query decode attention, 1 to 16 rows, head_dim 64, 128, 256, online softmax |
| `matvec_q8_0` | not filled | Q8_0 weights (ggml's block_q8_0); plain, or integer dot product where the device has it; in windows |
| `embed_gather` | not filled | f16 or Q8_0 rows; a table above one binding is read in windows of rows (262,144 rows tested) |
| `add_rms_norm`, `swiglu`, `argmax` | not filled | f32; argmax over 262,144 values, lowest index among equals |
| `sample` | not filled | the engine's chain: penalties, top_k, top_a, tfs, typical, top_p, min_p, the temperature stage (dynamic temperature, smoothing), xtc, then the pick; top_k 1 to 64 keeps the list, top_k 0 or above 64 sorts the row (radix, 4 bits a pass) and has top_p, min_p and temperature only; Philox 4x32-10 at (seed, counter + row); the same tokens as the host reference except a draw within one float rounding of a cumulative boundary over a long list |

The host builds the rotary angle table (`basalt/backend/rope_table.hpp`, from the engine's scaling contract, in double): no shader
computes an angle or uses f64. `host_as_buffer` is part of the neutral `Device`: CUDA maps a registered host allocation with
`cudaHostGetDevicePointer`, Vulkan uses its imported or host-visible memory.

`vulkan_toy_forward_test` runs two synthetic decoders through these ops alone, against double-precision host references. The
first (two layers, 256 wide, f16 weights, the prefix recomputed each step) agrees for eight greedy steps. The second is what a
real decoder step uses: RoPE (NEOX, partial, YaRN), grouped-query attention over an f16 KV cache that each step appends to,
Q8_0 weights and embedding table, the fused residual and norm, swiglu, and the argmax on the device, for sixteen steps on the
plain path (logits within 5e-3) and on the integer-dot path (the activations are quantised, so within 5e-2 and the same token
wherever the reference's margin is clear). Neither is a model.

Recording: `record_begin`, the ops, `record_end` write the dispatches into one command buffer with the barriers between them and
submit nothing; `replay` submits it once and again on the buffers' current contents (the recording holds the buffers, not their
values). A toy decoder step is 51 submits through the op table and 1 recorded, with bit-identical logits. The pipeline cache is a file
per driver under the platform's cache directory (the product name last), written when the device closes and checked (magic, size,
checksum) when it opens; a damaged file is ignored with its reason in the log. Lavapipe's cache holds only its 32-byte header, so a
cache hit is shown only on a driver that stores pipelines.

Rules the Vulkan shaders keep for the targets after lavapipe (the CI stand-in, whose timings are never a performance claim): every
shader works without cooperative matrix, which is only ever a probed fast path (NVK offers it for f16 and s8 only, no bf16); bf16 is
converted by a 16-bit shift, with no bf16 extension needed; and nothing assumes device 0 or a fixed PCI id: the pipeline cache file is
named from the vendor id, device id, driver version and pipelineCacheUUID, and every capability is read from the device at run time.

One model runs on Vulkan today, Qwen4-35B-A3B (above). A forced `--backend vulkan` with any other model is refused, and the refusal says what is missing for it.

Host memory, copy queues, events and large tensors (the foundation of the expert tier and layer streaming):

| Piece | How it is built | Proven on lavapipe | Needs a real GPU (a GB10) |
| --- | --- | --- | --- |
| Pinned host buffers (`alloc_host`) | host-visible, coherent memory, a cached type preferred; the device reads it where it is | a shader scales it in place | bus-speed behaviour |
| Registered host arena (`register_host`) | `VK_EXT_external_memory_host`; address and size must be multiples of `minImportedHostPointerAlignment`, else refused with that number | a shader reads and writes caller-owned memory with no copy | whether the driver offers the extension |
| A second queue (`make_queue`) | a transfer-only family when the device has one, else a second queue of the compute family, else the compute queue; the choice is logged. Buffers are shared between two families concurrently | the second compute queue; the choice is a pure function tested over fixtures | the transfer-only family and a real overlap |
| Events (`record`, `wait`, `signal_from_host`, `fire`) | one timeline semaphore each; device-side waits, polling, bounded host waits; a host event holds a queue's later work until fired | a copy held by a host event, a dispatch waiting on the copy's event, shown by order, never by timing | queues that really run in parallel |
| One queue only (a driver with no second queue, nothing to copy on) | the copy queue is the compute queue itself (`single_queue_plan`); a submit on it first sends the device queue's gathered batch, so work reaches the one queue in the order of the calls | the queue, copy, event, stream and hand-off tests run a second time with `BASALT_TEST_ONE_QUEUE=1` (ctest label `vulkan-one-queue`, tests `*_oneq`); the whole suite can be run so by hand: `BASALT_TEST_ONE_QUEUE=1 ctest -L vulkan-lavapipe` | a real card with one queue: never yet |
| Free memory | `VK_EXT_memory_budget` (the caps line says `budget`); else the total less what the backend allocated (`total minus own allocations`) | both paths | the budget on unified memory |
| Large tensors | a weight above `maxStorageBufferRange` is bound as windows of whole rows, one dispatch each; `matmul` and `matvec` only | the 192 MiB shapes, and a tall A, against a 128 MiB range | a 4 GiB range never splits at these sizes |

Not built yet: the copy queue for `upload` and `download` (they stay synchronous; the asynchronous path is `copy_async` with a host
buffer), splitting for the elementwise ops (they refuse a tensor above one binding), a buffer device address path and the MoltenVK
portability bits.

An empty card listing (a host without NVML, or every card hidden) no longer stops the start before the backend is chosen: with no
`gpu` setting the card choice waits, the reason is logged, and the backend is chosen from what answers. A `gpu` setting that names
a card is still refused when none is visible.
