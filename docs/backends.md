# Backends

A backend is one way to run the model on a device: a vendor runtime or a portable graphics API. The engine's existing CUDA
path is the reference backend and is untouched by this layer. The layer beside it, under `include/basalt/backend` and
`src/backend`, holds what every backend shares: the interface, the registry, the vendor policy table, the probes, the builder
that chooses and the text of `--list-backends`. It names no vendor type, no vendor error code and no kernel or shader object;
`tests/backend/neutral_headers_test` fails when a header or source of the layer does.

## The switch

| Setting | Where | Meaning |
| --- | --- | --- |
| `--backend auto\|cuda\|vulkan` | the engine and `basalt-bench` | `auto` (the default) takes the first backend in the device vendor's order whose probe passes. A name forces that backend. |
| `"backend"` | a model entry or `engine` of the server's config | The same word; the server forwards it to the engine. |
| `--list-backends` | the engine | Prints each compiled-in backend with its probe result and exits: 0 when one is available, else 1. |

A forced backend whose probe fails is an error naming the probe's reason, exit code 2, and never a fallback to another backend.
The engine reads no environment variable for this: the flag and the config key are the whole interface.

## The interface

`backend.hpp` declares, all in `basalt::backend`:

- `Backend`: `name()`, `enumerate()` (cheap: no device object, no memory) and `open(index)`.
- `Device`: `desc()`, `alloc`, `free`, `upload`, `download`, `queue()`, `sync()`, `ops()` and the optional recording calls.
  For streaming it also declares a copy queue (`make_queue`), pinned host memory (`alloc_host`, `register_host`),
  `copy_async` between host and device buffers, and `Event` (`record`, `wait`, `signal_from_host`) so the engine's expert tier can
  be written once against the interface.
- `Capabilities`: unified memory, f16 and int8 support, subgroup size, shared memory, largest buffer, total and free bytes.
  Unified memory is read from the device, never assumed; `Buffer::host` is null on a discrete card.
- `Outcome`: `ok` and a `why` that names the failed step and carries the API's own text. No vendor error code crosses the layer.
- `OpTable`: a plain struct of function pointers filled when a device opens: `scale`, `add`, `mul`, `silu`, `rms_norm_rows`,
  `softmax_rows`, `matmul`, `matvec`. A recorded or captured replay pays the dispatch once per shape, so no virtual call sits in
  the per-token path. A null field is an honest "not implemented": `--list-backends` prints `ops: 6/8, missing: matmul, matvec`
  and a parity test counts it as a failure for an op a pass claims.

## The registry

`registry.hpp` holds `BackendEntry {name, make}` in registration order. `register_backend` refuses a duplicate name with an error
line and keeps the first. `cmake/backends.cmake` writes `generated/builtin_backends.inc` with one `BASALT_BUILT_BACKEND(<name>)`
line per backend in `BASALT_BACKENDS`, and `src/backend/builtin.cpp` expands it into `register_builtin_backends()`. With no backend
enabled the list is empty and the file has no line.

## The policy table

`policy.hpp` and `policy.cpp` hold the one table, in preference order per vendor:

| Vendor | Order |
| --- | --- |
| NVIDIA | `cuda`, `vulkan` |
| AMD | `hip`, `vulkan` |
| Intel | `level-zero`, `vulkan` |
| Apple | `metal`, `vulkan` |
| software (Mesa, vendor id 0x10005), other | `vulkan` |

A name no build contains is skipped and logged as `not compiled in`. The vendor comes from the device at the requested index in
the first backend that lists one, and an NVIDIA device wins when several vendors are present.

## The probes

A probe has two levels. `Enumerate` loads the driver or loader, initialises it and lists the devices with vendor id, name and
capabilities: no device object, no allocation. `Full` opens the requested device, allocates 4 KiB, uploads 1024 f32 values
`v[i] = i`, runs the one trivial op `scale(x, 2)`, syncs, downloads and compares bit-exact; the first element that differs is
named. Every step names itself in the reason, so a failure reads like `launch: no kernel image is available for execution on the
device`. A loaded library is never enough, and a probe that says available with no device counts as unavailable.

For `auto` the builder lists every compiled-in backend, fixes the vendor, then runs `Full` in the vendor's order and stops at the
first that passes; the rest are logged `not probed, <winner> preferred and available`. A forced backend is probed alone.
`--list-backends` probes every one. `choose_backend` is a pure function over the reports, so the host tests run it over stubs,
including a probe that answers available for everything, which each failure case must reject.

## Adding a backend

A backend is a directory, a build option, a word in the list and a row in the policy table. The registration, the builder, the
switch and `--list-backends` do not change; the `choices` of the `backend` flag in `data/flags.toml` gains the word. Metal is the
worked example, on paper:

1. `src/backend/metal/` holds the backend, gated by `if(BASALT_BACKEND_METAL)`; `metal` joins `BASALT_BUILTIN_BACKENDS`.
2. `enumerate()` creates the system default device (vendor Apple, `unified_memory` always true: the buffer's contents are
   `Buffer::host`).
3. The command queue is the `Queue`, a command buffer is the `Recording`, a shared event is the `Event`, and a buffer in shared
   storage mode is the `HostBuffer`.
4. Kernels are written in the platform's shading language and compiled at build time into a library embedded in the binary.
5. The policy row already reads `metal` then `vulkan`. Without a Metal backend compiled in, an Apple device falls to the
   portable graphics API backend running on a translation layer, which reports vendor id 0x106B and takes `unified_memory` from
   its memory heaps, with no change to that backend.

HIP and Level Zero slot in the same way: their rows are already in the table and are skipped as `not compiled in` until built.

## Choosing for a model

A probe that passes says the device computes, not that the backend can run a given model. A `Workload` (include/basalt/backend/workload.hpp)
names the ops a model calls (by the op table's field names), the element formats of its tensors and the device bytes it keeps; the
builder and `choose_backend` take it. A backend whose probe passes but which lacks an op or a format, or whose device lacks the memory
(the free memory when the backend says where that comes from, else the total), is skipped with the missing list in its reason:
`cuda: skipped, cannot run <model>: missing ops: rope, attention; missing formats: q8_0; device memory: needs 20 GiB, has 8 GiB`. Under
`auto` the next backend in the policy's order is tried, on the same card (below); a forced backend is an error naming what is missing, and
nothing falls back. When every backend is skipped the refusal lists each reason. A request with no workload checks nothing, as before.
`--list-backends --model <name>` prints a `workload <name>:` section with one line per backend (`vulkan: runs <model>`,
`cuda: cannot run <model>: ...`) and shows the backend `auto` would pick for that model; the names are the ones `workload_named` knows
(`toy`, `toy-q8`, `dense-lite`; a `.basalt` pack will declare its own needs once the model adapter exists). `--backend-allow-unpaired`
lets a fallback use an unpaired device by ordinal. The logic is in the backend library (`list_backends_report`, tested over stub probes);
the engine's start only passes the words after `--list-backends` to it.

## Devices and pairing

Two APIs number the same cards differently, so an ordinal says nothing across them, and a machine may hold several GPUs of several vendors
(an iGPU and a dGPU, two NVIDIA cards, an AMD and an NVIDIA card). Nothing here assumes device 0 or a fixed PCI address: every device's
facts are read from the API when it is listed.

| Identity | Vulkan | CUDA |
| --- | --- | --- |
| device UUID, 32 hex digits | `VkPhysicalDeviceIDProperties::deviceUUID` | `cudaDeviceProp::uuid` (follow-up: the adapter does not read it yet) |
| PCI domain:bus:device.function | `VK_EXT_pci_bus_info`, when the device has it | `cudaDeviceGetPCIBusId` (read now) |
| LUID, where the platform has one | `deviceLUID` when valid | not used |

`pair_devices` (include/basalt/backend/pairing.hpp) matches the devices of one backend with those of another: by UUID first (both sides
must have one; two UUIDs that differ are two cards, whatever the PCI address says), then by PCI address (compared in lower case), then by
LUID; a device with none is unpaired, never guessed, and a device of the other side pairs once. A fallback from one backend to another
stays on the card the request was about: the first backend in the policy's order that lists a device gives the reference card, and a
later backend runs only on the device that pairs with it. An unpaired card is skipped (`no device pairs with <card> of <backend>`) unless
the request allows it, and then the device of the same ordinal is used and the log says `unpaired ... used by ordinal because that is
allowed`. A backend that lists no device (CUDA with the card hidden) leaves nothing to pair with.

`--device <word>` (and the `device` config key) names the card for every backend at once: an ordinal (one or two digits), the start of its UUID
(four or more hex digits) or its PCI address (`03:00.0`, the domain optional). The word is read against the first backend that lists a device;
the others follow by pairing, so one word is one physical card for every API. A word that matches none, or more than one, is refused with the
candidates listed, one to a line. `--list-backends` prints every device of every backend (with its kind: discrete, integrated, virtual or
cpu, from `VkPhysicalDeviceType` or the CUDA integrated attribute), then which device of the first backend is which device of each other and by
what key, and the devices that have no twin. The tests use fixtures: two cards
listed in opposite orders by the two APIs, an Intel iGPU with an NVIDIA dGPU, a device with no identity at all; a pairing by ordinal fails
the first. On lavapipe the UUID is read (it is derived from the driver version) and the PCI address is absent, and the log says so.

## What ships today

The neutral layer, the policy, the probe, the builder, the list text and the switch are in, and so is the CUDA backend: an adapter
over the runtime and the engine's existing launchers that fills six of the eight ops (`softmax_rows` and `matvec` are null and
listed as missing). The engine does not go through the adapter, so the CUDA path runs exactly as it did; the start only probes
before it. `hip` is refused as not compiled in until that backend exists.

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

#### What the driver made of a kernel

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

### Qwen4-35B-A3B on the Vulkan backend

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

#### Flags on a start on another backend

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

### Op coverage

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

What is left before a real pack runs on Vulkan, in order: the converter writes a dense F16 and Q8_0 pack the backend can read
(P3d), a model adapter declares which pack and ops a model needs and drives the steps (it does not exist), the ops of the first model, Qwen4-35B-A3B (GDN, QSA, HC, PLE, STQ and MoE routing),
which wait for the re-plan. A forced `--backend vulkan` with
a real model says so: it lists these as what the pack still needs.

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

## Queue priority, fill, bounded waits and the three contracts

`make_queue(out, QueuePriority)` takes `Normal`, `Low` or `High` in place of a bool. `fill_async(queue, buffer, off, bytes, value)`
writes a 32-bit pattern in the queue's order (the base class writes it through `upload`; a backend with a fill command overrides it).
`Event::wait_for(ns)` blocks for at most `ns` and a timeout names the bound (the base class polls `ready()`). What each backend does
(the CUDA column is on paper: this host builds no CUDA, and its two signature edits are untested here):

| | CUDA | Vulkan |
|---|---|---|
| `QueuePriority` | `cudaStreamCreateWithPriority`: High is the range's greatest priority, Low the least, Normal the middle | the device has one spare queue, so one level: the second queue is created with `VK_KHR_global_priority` HIGH where the device has it (and falls back to no global priority when the process is not allowed it), else every queue is at priority 1.0. `make_queue` records the priority asked on the queue and logs it with what the device gave |
| `fill_async` | `cudaMemsetD32Async` | `vkCmdFillBuffer` on the given queue, offset and size multiples of 4 |
| `Event::wait_for` | a poll loop over `cudaEventQuery` with a sleep (the base class does exactly this) | `vkWaitSemaphores` with the timeout |
| `host_visible_device_bytes` | not set (a discrete card's BAR is not reported) | the largest device-local heap that has a host-visible memory type (the whole heap where memory is shared with the host); the caps line says `host-visible device memory: N MiB` |

The contracts, stated in `backend.hpp` and asserted by `device_contract_test` on the recording device and by `vulkan_contract_test` on
a Vulkan device: the caller holds a buffer until an event recorded after the work that uses it has completed, and frees it then; a
failed submit settles every event failed (`ready()` is true) and a wait on one returns the error, never success and never a hang;
events are destroyed before their queue and queues before the device. The Vulkan device checks the first in debug builds (on by
default where NDEBUG is not defined, `set_lifetime_check` otherwise): a buffer freed while a submit that no completed event covers
still uses it is counted and logged, and the free is still deferred so nothing is corrupted. The library's own staging buffers are
exempt. The Vulkan device never destroys what pending work still names, because a driver aborts the process when it does: an event dropped
while its signal is pending has its semaphore parked until the value is reached and every queue is idle (later calls reap it); a queue
let go with a submit pending keeps its command pool and fences until those fences signal; a buffer freed under queued work is held
until the next drain; and a device let go with work that nothing will end, after a bounded drain, logs it and leaks the device, its
memory and its queues instead of destroying them (`vulkan_retire_test`).
