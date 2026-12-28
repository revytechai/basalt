# Backends

A backend runs a model on a device through one GPU interface. Two are built today:

| Backend | Runs | Notes |
| --- | --- | --- |
| `cuda` | every model | The reference. Models run on the engine's own CUDA kernels. |
| `vulkan` | Qwen4-35B-A3B | Slower than CUDA, prompts most of all. [Its page](backends/vulkan.md). |

## Choosing a backend

| Setting | Meaning |
| --- | --- |
| `--backend auto\|cuda\|vulkan`, or `backend` in the server's config | `auto` (the default) takes the first backend in the vendor's order that works. A named backend is used or refused (exit code 2), never replaced. |
| `--device WORD`, or `device` | The device, for every backend: its number, the start of its UUID (four or more hex digits) or its PCI address. |
| `--backend-allow-unpaired` | Lets a fallback use the device of the same number when it cannot tell whether that is the same card. |
| `--list-backends` | Prints every backend, its devices, and what `auto` would pick or why it refuses. Exit code 0 when some device works, also a CPU one that `auto` does not take, else 1. |

The vendor's order:

| Vendor | Order |
| --- | --- |
| NVIDIA | `cuda`, `vulkan` |
| AMD | `hip`, `vulkan` |
| Intel | `level-zero`, `vulkan` |
| Apple | `metal`, `vulkan` |
| software, other | `vulkan` |

`hip`, `level-zero` and `metal` do not exist yet; they are skipped as `not compiled in`. With devices of several vendors, NVIDIA's order is used.

A backend works when its probe passes: it opens the device, runs one small computation and compares the result bit for bit. The log says why a backend was
skipped. A device that is a CPU (Mesa's lavapipe) is used only when `--device` names it.

`CUDA_VISIBLE_DEVICES` hides cards from CUDA only. When it hides every card the start is refused; `--backend vulkan` uses a card all the same.

## Devices and pairing

Two interfaces may number the same cards differently. A fallback from one backend to another stays on the same physical card: devices are matched by UUID,
then by PCI address, then by LUID. A card without a match is skipped, unless `--backend-allow-unpaired` is given. `--list-backends` shows the matches.

## Reading `--list-backends`

`ops: N/M` says how many of the interface's operations a backend has. Vulkan has all of them. CUDA has only the few that the probe and the tests use, and that is
no gap: its models do not run through this interface.

## For developers

The interface is `include/basalt/backend`, the shared part `src/backend`. Neither names a vendor's types or error codes (`neutral_headers_test`).

| Part | What it is |
| --- | --- |
| `Backend`, `Device`, `Queue`, `Event` | Listing and opening devices; memory; work in order; waiting. The rules for each call are in `backend.hpp`. |
| `OpTable` | One function pointer an operation. Null means the backend does not have it. |
| `OpModel`, `register_op_model` | A model written on these operations. Generate, serve and the bench run it without further changes. |
| `Workload` | What a model needs: operations, element formats, memory. A device that lacks some of it is refused, and the message names what. |

Three rules every backend keeps (`device_contract_test`, `vulkan_contract_test`): a buffer is freed only after the work that uses it has completed; a failed
submit makes its events fail, so no wait hangs on them; events end before their queue, and queues before the device.

To add a backend: a directory `src/backend/<name>`, its word in `BASALT_BUILTIN_BACKENDS` (`cmake/backend/choice.cmake`) and in the `choices` of the `backend`
flag (`data/flags.toml`), and a row in the vendor table (`src/backend/policy.cpp`) if it has none.
