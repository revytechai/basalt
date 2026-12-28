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

The Vulkan backend has a page of its own: [what it needs, the model it runs, its flags and its ops](backends/vulkan.md).

## Queue priority, fill, bounded waits and the three contracts

`make_queue(out, QueuePriority)` takes `Normal`, `Low` or `High` in place of a bool. `fill_async(queue, buffer, off, bytes, value)`
writes a 32-bit pattern in the queue's order (the base class writes it through `upload`; a backend with a fill command overrides it).
`Event::wait_for(ns)` blocks for at most `ns` and a timeout names the bound (the base class polls `ready()`). What each backend does:

| | CUDA | Vulkan |
|---|---|---|
| `QueuePriority` | `cudaStreamCreateWithPriority`: High is the range's greatest priority, Low the least, Normal the middle | the device has one spare queue, so one level: the second queue is created with `VK_KHR_global_priority` HIGH where the device has it (and falls back to no global priority when the process is not allowed it), else every queue is at priority 1.0. `make_queue` records the priority asked on the queue and logs it with what the device gave |
| `fill_async` | the base class: the pattern goes through `upload` | `vkCmdFillBuffer` on the given queue, offset and size multiples of 4 |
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
