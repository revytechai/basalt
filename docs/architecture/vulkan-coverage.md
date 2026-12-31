# The Vulkan coverage matrix

`data/vulkan-coverage.tsv` says what the Vulkan backend reaches of the surface a CUDA user reaches: one row per item, with the item's status on Vulkan, the test that proves it and who needs it. `tools/check_vulkan_coverage.py` checks the table against the sources it was cut from and fails when the two disagree. The backend's own page is [Vulkan](../backends/vulkan.md).

Columns: `id | target | status | test | needed_by | source | ticket | note`. The status is one of `covered-and-tested`, `implemented-untested`, `missing`.

The guard cannot know that the test a covered row names exercises the row's item, nor that it passed on this revision: the reviewer of the change that makes a row covered checks the first, and the complete test run checks the second.

## Adding a row

1. The item comes from a source: a flag of `data/flags.toml`, a route of `serve/`, a sampler parameter, a model of `src/models/registry_table.cpp`, a pack of `docs/models/models.json`, a weight type of `src/artifact/gguf_file.cpp`, a KV format, GPU mode or slot count of an adapter, or a virtual method of `include/basalt/model/adapter.hpp`. The guard re-cuts those and fails when an item has no row.
2. `target` is `all` while the item has no target of its own; another target is another id.
3. `status` is `covered-and-tested` only when the named test ran green on this revision, `implemented-untested` when the behaviour is there and no test proves it, and `missing` when it is not there.
4. `test` names the test that proves it (a ctest name, a pytest file or `FILE::TEST`). A `missing` row names its red test, or gives a reason: `no-known-path:` or `needs-hardware:` and a sentence.
5. `needed_by` is `qwen4` for what a user of Qwen4-35B-A3B on one GPU reaches, else the model, else `spec only`.
6. `source` is where the item comes from, `ticket` the number of the work package, `note` why the row has its status.

A `missing` row with neither a red test nor a reason is on the list of the rows still to fill, `data/vulkan-coverage-unfilled.txt`. An item that is new in the sources may join it; a row that main has and does not list may not: the guard fails then. Two branches that both take lines off that list are merged by taking the lines off again: every key that is on the list in either branch and still has neither a red test nor a reason stays on it, and a key that one branch gave a red test comes off it.

## Adding a red test

One folder per red test, `tests/red/GROUP/ITEM/`, found by its place and never by a shared list. The folder holds the program's source, its own `red.cmake` (the target it builds) and an `entry.json`:

```json
{"rows": ["flag-engine:rope-scaling"], "code": "flag-refused", "needs": "none", "binary": "red_rope_scaling_test", "subjects": ["real", "right", "wrong", "lazy", "control"]}
```

- `rows` are the ids of the matrix rows it stands for; each of those rows names this red test in its `test` column.
- `code` is one of the runner's fixed list: `symbol-absent`, `op-absent`, `flag-refused`, `form-refused`, `wrong-value`, `too-slow`, `not-supported`.
- `needs` says what the real run needs: `none`, `gpu`, `pack` or `gpu and a pack`.
- `binary` is the program's name. The runner runs it five times: `--subject=real`, `--subject=right`, `--subject=wrong`, `--subject=lazy`, `--subject=control`.

The helpers in `tests/red/support/` are what the next test gets for nothing: `red_start.hpp` (the small pack and the start of the program), `red_code.hpp` (the code of the entry, and the fault a run may be asked to fail with), `red_measure.hpp` (the distance between two sets of logits), `red_speed.hpp` (both engines on the same prompt in turn, three runs each, the engine's own line and the medians; a run that does not end with 0 has no figures) and `red_kv_forms.hpp` (the cache forms, in the bytes they need).

The program is an interface the check drives, so the program as it is and the fakes answer the same calls. Against the program as it is the check must fail with the code, against the right fake it must pass, against the wrong fake it must fail, and against the lazy fake it must fail too. The runner (`cmake --build BUILD --target red`) exits 0 only when all five hold for every entry, and an entry without a lazy run is an error.

The lazy fake takes the setting and does nothing about it: it takes the cache form and stores another one, it takes the requests and runs them one after the other, it takes the rope flags and rotates with the trained angles, it opens the pack and computes with the wrong experts. It is the run that catches a check which only reads the setting: a check that a flag, a word or a constant is accepted is no red test. Where the setting reaches the model, the lazy fake is the program itself: the flag taken and the setting left out of the request.

The control run is the program as it is again, with the neighbouring setting that works today (the requests the backend runs at once, the cache form it runs, the factor that changes nothing, the experts it reads, the runs it captured): it must pass, because it is the run that shows the real path reaches the end of the check. An entry without a control run is an error, and the runner fails when the control fails or skips where the program as it is does not.

The fakes are small honest implementations on the host, not tables of the expected answers: each computes what it claims to compute. The value a check compares comes from the program's own device or session, never from a computation the test makes in its place: the reference is the test's own, the answer under test is the program's. Every new entry shows in its review that lifting the refusal alone leaves it red: the refusal is lifted, nothing else changes, and the entry is still red, on a value or on an error of the model.

What the runner gives a run and takes from it: the word right after `RED ` is the code, and no other word of the line counts, so a failure for another reason (the device lost, no memory, a broken pack) says `RED unexpected: ` and the entry is refused; what a run says and how it ends must agree: one that says `RED` and ends with 0 or with the status of a skip, and one that fails and says nothing of `RED`, is a problem of the entry, for all five subjects; a run that ended by a signal is not a run that failed its check; `BASALT_RED_FAULT` makes the start fail with those words instead of opening the model; `BASALT_RED_RUN_DIR` names the folder of the runner's own run, where the files of an entry's runs lie, so no other run's files are ever read; an entry that asks for a card does not get the settings that name the set's software driver, so it runs on the machine's own driver.

## Moving a red test to the green suite

When the feature is there, the red test passes against the program as it is and the runner fails with "move it to the normal suite". Then the check moves into the normal tests (a ctest under `tests/`, or a pytest), the red test's folder goes away, the row's status becomes `covered-and-tested` with the new test in its `test` column, and the row comes off `data/vulkan-coverage-unfilled.txt`.
