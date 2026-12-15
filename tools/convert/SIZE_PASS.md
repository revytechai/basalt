# The size pass, and splitting a section no part can hold

## What the size pass is now

`tools/convert/size_pass.py` holds the model-neutral half: `check_part_limit` (the first section a part of
`--max-part-gb` cannot hold, refused with the size and the limit that would hold it), `large_sections` and
`print_size_plan`. `tools/model_file.py`'s `ModelWriter` holds the other half: it refuses a section one part cannot
hold **before** it reads a byte of that section (`add_bytes`, `add_file`, `add_chunks` with a declared size,
`add_parts`, whose size is known from the parts' declared sizes). `convert.py --dry-run` runs any `--checkpoint`
family's builder against a size-only writer (`ModelWriter(sizes_only=True)`) — the writer a `size_pass.SizePass`
hands the builder — which records the sections' sizes and writes nothing, then prints the plan and refuses what does
not fit.

## The gap this leaves: Hugging Face caps a file at 500 GB

A section is never split across parts: `plan_parts` cuts the pack at section boundaries, so a section larger than a
part makes the whole pack unconvertible (Ergo's `experts` section is 575 GB, the `--max-part-gb 480` default is set
for the 500 GB cap). Raising `--max-part-gb` makes a local pack of one file, but a pack for Hugging Face must have
every *file* under 500 GB, which means the big section itself has to be smaller.

## The design: `--split-section NAME=per-layer`

Opt-in, per section: `--split-section experts=per-layer` writes the section as one section per layer
(`experts.L0`, `experts.L1`, ... in layer order) instead of one `experts` section. Each per-layer section holds that
layer's blobs at the same blob alignment (4096) and in the same order as today, so the concatenation of the
per-layer sections is byte-identical to today's `experts` section; only the section boundaries move. The pack's
`experts.layout` keeps one line per layer and gains the section the layer lives in (`layer 39 39 experts.L39 0
35651584`), because the reader must now find the layer's part.

**What already works, on both sides.** The part cutter cuts at section boundaries, so the per-layer sections land in
different parts by themselves; `ModelFile.part_of` (Python) and `File::range(name)` / `Section::part` (C++,
`include/basalt/core/model_file.hpp`) already say which part holds a section and give its offset inside that part, so
reading `experts.L39` from whichever part holds it needs no new plumbing. The size pass needs no new code either: the
plan lists the per-layer sections, each of which fits a part, so the refusal disappears.

**What the readers must change.**

1. *The layout reader* (`src/models/ergo/pack.cpp`, `load_experts`, and `pack.hpp`'s `expert_offset`): today a layer's
   experts are at `experts_range.offset + layer_offset + e * blob`, one base for the whole section. With per-layer
   sections the base is per layer: the reader resolves `experts.L<n>` (or the section name the layout line carries) to
   its own `FileRange` and adds the layer's offset inside it. The bounds check (`off + span <= experts_range.bytes`)
   becomes a check against that layer's section.
2. *The expert cache* (the resident set of the routed experts): it preads a whole expert blob with one pread from the
   part that holds the `experts` section. With per-layer sections it must hold a handle per layer's part (the pack
   already keeps one handle per part) and pread from the layer's own file, so the cache's "one file for all experts"
   assumption becomes "one file per layer", with the layer's part resolved once at load.
3. *The pack identity* (`src/program/model_registry.cpp`, `identify_pack_meta`) parses `experts.layout` to name the
   pack's quantization; it must accept the per-layer form of the same lines.
4. *The glue rule* (`tools/model_file.py`, `glue_names`) keeps `gguf` and the sections a tensor lives in in one part;
   the per-layer expert sections are independent and may be cut anywhere, so they need no glue.

This is a design, not an implementation: the option does not exist yet. The size pass above is what a real conversion
runs first, so the split would be planned (and refused when a per-layer section still does not fit) by the same code
path.
