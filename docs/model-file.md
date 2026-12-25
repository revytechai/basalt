# `.basalt` model file

One file holds everything the engine, the server and the vision sidecar load: weights, tokenizer and chat template, MTP or DSpark
drafter, 8-bit hyper-connection copies, vision projector, and the GGUF metadata with default sampling. Flags and the expert profile are
not in it.

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 3, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB; a pack too large for one file comes in [parts](#packs-in-parts). Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** every pack written now is version 3, in one file or in parts; the engine reads version 2 packs (one file) too. Version 1 files convert with
  [tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).

## Packs in parts

Hugging Face takes files of up to 500 GB, so a larger pack comes in parts: `NAME-01.basalt`, `NAME-02.basalt`, and so on. A pack
that fits in one file stays a plain `NAME.basalt`; the engine reads it as a pack of one part.

- **Run part 1.** `--model NAME-01.basalt` is the only part `--model` takes; the engine finds the others beside it by
  replacing the trailing `-01` with `-02`, `-03`, ... in the same folder, and nothing else. Another part passed to
  `--model` fails with `NAME-02.basalt: not part 1`. Keep the parts together and under those names when you download or move them.
- **What a part holds.** A section is never split, so each part holds whole sections. Part 1 holds the header and the index:
  each section's part and offset in that part's file, and every later part's size and the pack's id. Every other part has a short
  header of its own (its number, the pack's id and its own sections), so the engine tells a file of another pack from a part
  of this one. A missing part fails with `NAME-02.basalt: missing`, a part of another pack with `NAME-02.basalt: not this pack`,
  a short one with `NAME-02.basalt: truncated`. The layout is in [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Convert.** `tools/convert/convert.py --max-part-gb N` (default 480, in GB of 10^9 bytes) cuts a pack larger than N at section
  boundaries into parts, filling each part in section order. One section larger than N is an error naming it.
- **Re-split an existing pack** without reconverting; every section arrives byte for byte and is checked against its hash:

```sh
python3 tools/resplit.py PACK-01.basalt --out DIR --max-part-gb 480     # new files in DIR; a large limit joins the parts
python3 tools/resplit.py PACK.basalt --in-place --max-part-gb 480       # cut one file where it lies, no second copy
```

  `--in-place` moves the later parts out of the file's tail chunk by chunk, reading each chunk back from the disk before it
  shortens the file; run the command again to continue after an interruption.
- **Tools.** `verify_pack.py`, `tools/model_file.py` and the server read a pack of parts through part 1 and count it once, with its
  size the parts together. Tools that add a section to a pack (`--into`) or take a pack as input (`--sections-from`, `--splice`)
  read one file: join the parts first with `resplit.py`.

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

Each pack's sections, inputs and converter command are on the page for its model.

## Transpose the tensors of a pack

A pack whose tensors were written in the wrong orientation makes the model answer with garbage; such a pack can be
patched in place, without reconverting it:

```sh
python3 tools/transpose_tensors.py PACK --match 'blk\.[0-9]+\.ffn_(up|down)_shexp\.weight' --dry-run
python3 tools/transpose_tensors.py PACK --match 'blk\.[0-9]+\.ffn_(up|down)_shexp\.weight' --backup DIR
python3 tools/transpose_tensors.py PACK --undo DIR
```

- **What it transposes.** The tensors are picked by a regular expression over the meta section's tensor table; the whole name must match it. Each picked tensor must be 2-D and BF16 or F32, and two tensors that cover the same bytes are refused. The dry run lists what a pattern picks and changes nothing.
- **The orientation.** A shape is `[columns, rows]`, and the loader reads the bytes as rows of columns elements. For a shape of `[3, 5]` that is five rows of three values; the bytes of a tensor in the wrong orientation are stored the other way round, as three rows of five values. The tool rewrites them as five rows of three, the orientation the shape declares, so the loader reads the matrix the bytes held, transposed. The shape itself does not change: the loader reads the bytes through the GGUF header's `ne`, and a section cannot grow in place.
- **The backup.** Use one of the POSIX shell commands above. Choose a new backup directory whose parent already exists if you need the backup to survive a power loss. The tool saves the header, meta and selected tensors, syncs the backup and reads it back before it writes the pack. Keep the backup directory and its contents intact until you have verified the repaired pack. Use the same account for undo. Each selected tensor needs one open file descriptor through verification and recovery. If the open-file limit is too low, the tool stops before writing the pack.
- **What undo checks.** Undo checks the saved layout, metadata and tensor ranges against the original header. It verifies the remaining section bytes before writing. For a partly written header or tensor, every byte must match its position in the original or transposed version. Undo refuses metadata edits and changes elsewhere in the sections. A change that exactly matches a possible partial write is indistinguishable from one.
- **What an interrupted run leaves.** The tool holds an advisory lock against other runs. If a transpose write raises an error, it tries to roll back immediately. If rollback fails, the process stops, or undo is interrupted, keep the pack and backup together and run `--undo DIR` again. Undo can recover a partial write when the bytes match the two expected versions. Keep other writers away during transpose and undo.
- **Warm copies.** If the transpose changes any section digest, the source identity changes and the engine refuses a warm copy with the old identity. The engine logs the copy's path when it refuses the copy. You can remove it. The engine runs without a warm tier, and this build has no command to write a new copy. A symmetric transpose can leave the original identity valid.
- **One file.** A pack of parts is refused; join it first with `tools/resplit.py`.

## DeepSeek pack

Sections, the DSpark drafter and how to attach it: [DeepSeek packs](model-file/deepseek.md#deepseek-pack).

## DeepSeek native pack

Built from DeepSeek's release: [DeepSeek packs](model-file/deepseek.md#deepseek-native-pack).

## Flash-Next packs

NVFP4, QAD and FP4-Local: [Flash-Next packs](model-file/qwen38-flash-next.md).

EXL3 (converted from an ExLlamaV3 checkpoint): [Flash-Next EXL3 pack](model-file/qwen38-flash-next.md#flash-next-exl3-pack).

## Qwen3.8-27B pack

Sections, both checkpoints and the `NVFP4_PLANES` tensor type: [Qwen3.8-27B pack](model-file/qwen38-27b.md).

## Qwen3.6-35B-A3B pack

Built from the BF16 checkpoint with GPU-quantized NVFP4 routed experts: [Qwen3.6-35B-A3B pack](model-file/qwen36-35b-a3b.md).

## Qwen4-35B-A3B pack

Sections, the calibrated experts and the int8 dense copy: [Qwen4-35B-A3B pack](model-file/qwen4-35b-a3b.md). The published pack: [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt); how to run it: [guide](models/qwen4-35b-a3b.md).

## Hy4-flash NVFP4 pack

The NVFP4 pack: [Hy4-flash packs](model-file/hy4-flash.md#hy4-flash-nvfp4-pack). The test pack from a Q4_K_M GGUF is on the same page.

## Inkling 2 Mini pack

[Inkling 2 Mini pack](model-file/inkling2.md).

## Gemma 4 pack

[Gemma 4 pack](model-file/gemma4.md).

## ERNIE-5.5-Flash pack

[ERNIE-5.5-Flash pack](model-file/ernie55.md).

## Check the sizes before a long conversion

A conversion of a very large model can run for hours. Run the size check first, so a pack that cannot fit fails in seconds
instead of after hours of streaming:

```sh
python3 tools/convert/convert.py --checkpoint ERGO_DIR --out ERGO.basalt --dry-run   # the size pass alone, writes nothing
```

- **The size pass.** With an Ergo `--checkpoint`, the converter works out the size of the two large sections, `experts` and
  `gguf`, from the checkpoint's plan, before it reads or writes any weight. It prints each size, then whether they fit a part
  of `--max-part-gb`. A section larger than one part is refused, and the message names the section, its size and the
  `--max-part-gb` value that would hold it. Every real Ergo conversion runs this pass first.
- **`--dry-run`** plans without writing the output pack. With `--gguf` (except GGUF files of [Inkling 2](model-file/inkling2.md), a model family) it prints every section's offset
  and size. With an Ergo `--checkpoint` it runs only the size pass. With any other `--checkpoint` (except DeepSeek-V4.1, below) it runs that converter
  in a size pass: the writer records each section's declared size, writes nothing, prints the large sections and refuses one
  larger than a part; a size pass that records no section at all is refused ("no sections recorded"), never reported as a
  fit. Three cases refuse `--dry-run` with an error and write nothing: an Inkling 2 GGUF; a DeepSeek-V4.1 `--checkpoint`
  (no dry run exists; the real run refuses an oversized section as it reaches it); and `--sections-from` combined with
  `--checkpoint` (drop `--dry-run` or one of the two).
- **Every family refuses an oversized section.** The pack writer checks each section's declared size against
  `--max-part-gb` before it reads the first byte of that section, with the same message as the size pass; a section the
  converter does not size up front is checked as it is written. The dry run lists such a section as not checked and gives
  no fit verdict while one remains.
- **`--max-part-gb N`** (default 480, in GB of 10^9 bytes) is the largest file a pack may have; see
  [packs in parts](#packs-in-parts). A section is never split across parts. The size pass checks each section, not the pack total, so a local pack stays in one file only when the limit is also
  larger than the whole pack; the format's offsets are 64-bit. A pack for Hugging Face needs every file under 500 GB.
- **Disk space.** Also check that the output disk has room for the whole pack: at least the sum of the two large section sizes
  the size pass prints, plus the 64 KiB header and up to 2 MiB of alignment per section.

The checkpoint converters share their common steps in `tools/convert/pack_build.py`: staging the pack beside its destination,
writing the tokenizer sections, writing the expert payload, publishing the finished pack atomically, and removing the staged file on
any failure. This is internal and adds no option.

Manual pages, in mdoc format in the source tree: `basalt-convert(1)` in `man/basalt-convert.1` (the converter) and
`basalt(5)` in `man/basalt.5` (the pack format and its metadata keys). Read them with `man ./man/basalt.5`.
