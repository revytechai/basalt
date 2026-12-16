# Generic speculative decoding

Speculative decoding is optional, and it is used whenever a compatible drafter is available. The code is model-neutral and lives in `src/spec/generic_spec.hpp` and `src/spec/generic_spec.cpp`, with the batched rows of a verify window in `src/spec/verify_rows.hpp` and the decode loop and the call a runner makes in `src/spec/spec_run.hpp`.

## The call a runner makes

`run_with_spec(target, config, request, result, err)` is the one call. The runner gives it the target model as a `Verifier` (the k-token verify pass: n rows through the model, the greedy pick after each row, and the tapped hidden states a drafter wants), and a `SpecRunConfig`: the `spec.drafter` value, the pack's source identity, the drafters found next to the pack (`find_drafters`) and a factory that loads one. It chooses the drafter (`select_drafter`), runs `generate_greedy` and hands back the tokens, the log line saying what was chosen and the `spec_*` columns (`result_header` and `result_row` add them after the runner's own).

`generate_greedy` runs the prompt through the target in one window and commits its tapped rows to the drafter. Each round then asks the drafter for a block after the anchor (the last committed token, not yet run), verifies the anchor and the drafts in one window, keeps the accepted prefix plus the target's own pick (`greedy_accept`) and commits the tapped rows of the kept positions to the drafter. Rejected rows are never committed to the drafter, and the next window overwrites them in the KV cache. With no drafter the window is the anchor alone, a plain decode loop, so the tokens are the same either way. A block is cut so it never asks for more tokens than the run still needs or more rows than the cache holds; the run ends at `max_new` tokens, after a stop token, or when the cache is full.

With `auto`, a drafter that is tied to the pack but cannot be loaded makes the run go on without one (`spec: none: ...` with the reason). A named drafter that is missing, not tied to the pack or not loadable is an error and nothing runs.

`ErgoVerifier` (`src/models/ergo/kernels/spec_target.cuh`) is the Verifier of the Ergo model on the GPU: it runs a window with `verify_window_launch`, returns the taps of the layers the drafter taps, and keeps the routed experts of the last window so `layer_expert_union(layer)` gives the experts the window needs in that layer. A runner that has the model on the device builds one and passes it to `run_with_spec`; no runner program in this tree does that yet.
## Choosing a drafter

`select_drafter(request, pack_identity, found)` decides:

- **auto** (the default): the first compatible drafter by name. Compatible means the drafter drafts at least one token (`block_size > 0`) and `drafter_tied_to`: the identity the drafter records for its target is set, the pack's identity is set, and the two are equal. A drafter made from other model files is never used.
- **off**: no drafter.
- The caller that builds a `DrafterDecl` from a drafter's files sets its `name` and `target` identity; `parse_dspark_config` fills only the method, block size and tap layers.
- **named**: that drafter, if it is compatible. A named drafter that is missing or tied to another pack is an error, not a silent fallback.

With no compatible drafter the model runs without one and the log line starts `spec: none:` and says why.

## Checking drafts

- `greedy_accept`: the longest prefix of drafts equal to the target's own greedy picks, then the target's pick at the first mismatch (or one bonus token when all match).
- `sampling_accept`: draft i is accepted with probability min(1, p/q). `residual_distribution` gives the replacement distribution, the normalized positive part of p minus q (p itself when that is all zero).
- `expert_union`: the router picks of all rows of the window, grouped by expert, so each expert is read once and the rows that use it are listed.
- `kv_begin` / `kv_commit`: the committed length moves past the anchor row and the accepted drafts; rejected rows are overwritten by the next write.
- `attention_rows`: the attention branch over the rows of a window, each row causal, computed row by row with the decode-step op as the reference a batched kernel will be held to. It refuses a window that runs past the KV cache. The test checks causality (a row's output does not change when later rows change), the cache rows written, and the refusals.

## The k-token verify pass on the GPU (Ergo)

`verify_window_launch` (`src/models/ergo/kernels/ops.cu`) is the target's check of a window: the anchor token and up to k drafted tokens, n rows at consecutive positions, in one pass over the layers. Every row is embedded, then the layers run in order with every row passing layer l before any row enters layer l + 1, each row on its own position's KV rows. Because a row's attention reads only the rows below it, the picks are those of n decode steps on the same tokens; the test holds them to `ref::decode_step` and to `ref::verify_window` (`src/models/ergo/ref_verify.hpp`, the layer-by-layer reference), with the taps and KV rows within one BF16 ulp and the routed experts exactly.

Taking the rows layer by layer is what makes the expert union of the window known per layer: the call reports each row's routed experts per layer (`moe_idx`, `[n_layers, n, top_k_cap]`), and `expert_union` groups them so each expert is read once for the whole window. It also reports each row's residual stream after the tapped layers (`taps`, `[n, n_taps * hidden]`), the rows the drafter's `commit` takes. A tap is the stream after that layer has run (0-based).

The call checks every input before its first launch (window inside the cache, tokens inside the vocabulary, tap layers inside the model, `moe_idx` and `top_k_cap` set together, with `top_k_cap` at least the widest MoE layer's `top_k`, buffers and workspace) and refuses with `cudaErrorInvalidValue`, leaving every output untouched.

## Result columns

`spec_csv_header()` is `spec_method,spec_k,spec_acceptance`. A run without a drafter writes `none,0,0`.

## DSpark

`parse_dspark_config` reads a DSpark drafter's `config.json`: the tapped target layers (`target_layer_ids`), `block_size`, the geometry, and the Markov and confidence head settings. Amazon Ergo's drafter taps layers 1, 16, 31, 46 and 61 and drafts 8 tokens per block.

## Drafter interface, loader and the DSpark reference

src/spec/drafter.hpp is the interface every drafter implements: decl() (method, name, tap layers, block size, the
target pack identity it was made for), commit() (the target's tapped hidden states for the positions it ran) and
draft() (the proposed tokens after an anchor, with confidences when the drafter has a confidence head).

A DSpark drafter directory holds config.json, model.safetensors and basalt-drafter.json, the sidecar that ties it
to one target pack: {"target_identity": "<64 lowercase hex digits>"}. Without the sidecar the drafter is untied, and auto-detect
never picks it. The loader checks every tensor the backbone and heads need by name, dtype and shape.

DSparkCpuDrafter is the CPU reference of a DSpark drafter with a Qwen3-style DFlash backbone, in float32 over the BF16
weights, with the target's shared embedding and output head. Ergo's drafter (Amazon-FMR/Ergo-dspark) is a declared
config of it. Block causality follows vLLM's rule: is_causal, else dflash_config.causal, else sliding-attention
layers are causal. Without sample_from_anchor the block is the anchor plus block_size mask rows and draft i comes
from mask row i; with it the block is block_size rows and draft i comes from row i.
