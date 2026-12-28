# Building and testing

`cmake --workflow --preset release` configures `build/` and builds the default models into `build/bin/` and the server's Python
environment into `build/.venv` (the [README](../README.md)'s quick start). The rest of this page is for builds of your own:
some models, the tests, another generator. Windows: [platforms](platforms.md).

A build writes its programs into `<build>/bin`, its Python environment into `<build>/.venv`, and nothing into the source
tree. A program holds no path of the machine that built it. The build writes one small file, `basalt-build.paths`, beside
the programs as its last step: the source tree, the environment and the folder the programs are in. A program in the build
folder reads it and so finds `serve/` and `data/` in the source tree it was built from, and the environment its build
made. It believes the file only when it is a regular file that root or the program's owner owns, that nobody else can write
and that names the folder the program is in: copy the folder of programs to another machine, or move the build folder, and
the programs ignore the file (one warning line says why) and look for their files next to them, as a release does. One in
an unpacked release finds them, and the release's own `.venv`, above its own `bin/`. The file is no part of a release
archive, of the Docker image or of `cmake --install`: all three take the programs by name. A `.venv` you make by hand at
the top of the source tree is taken before the build's. `-DBASALT_BIN_DIR=<dir>` puts the programs somewhere else (the
file goes there too, and nothing is written when `<dir>` is `bin/` of a source tree; `-DBASALT_BIN_DIR=$PWD/bin` gives the
layout from before) and `-DBASALT_VENV_DIR=<dir>` the environment. A build that writes into a folder another build
used says so when it replaces that build's file.

A program runs things from the two folders the file names (the server from the source tree, Python from the
environment), so it uses them only when nobody else decides what is in them: they belong to root or to the program's
owner and nobody but the owner can write them. A folder that another user owns or that everyone can write is not used, and
the warning line says what to do (build as the account that runs the program). A folder the owner's group can write is
used and the line says so, because whoever is in that group then decides what runs; a Python interpreter the group can
write is not used. Neither applies to a group with nobody but the owner in it (the private group Debian and Ubuntu give
every user). This looks at the folders and the interpreter, not at every file inside the source tree.

## What a build needs

The configure checks these before anything compiles, and stops with one line naming what is missing, what it found and
where to get it:

- nvcc. The minimum is the major.minor part of the default `CUDA_VERSION` in `.github/workflows/release.yml`.
  On a fresh configure, set `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` to choose it, or set `CUDACXX`. Otherwise the
  search uses `CUDA_PATH` as a hint before `PATH`, with `/usr/local/cuda/bin` as a fallback. Visual Studio uses
  the toolkit of the toolset's `cuda=` or of `CUDA_PATH`, which needs its Visual Studio integration.
- A generator Basalt builds with: Ninja (with `ninja` on `PATH`; on Windows, inside the Visual Studio environment), Unix
  Makefiles, or Visual Studio 2022 or newer.
- GCC 13 or newer on Linux, MSVC 19.44 or newer on Windows. Clang is accepted as it is, untested.

`CMakePresets.json` needs CMake 3.30 or newer (it picks the host's preset file under `cmake/presets/`); a configure by hand
needs 3.24.

To compare a source build with an archive, check the `basalt: nvcc` line at configure time against the archive's
`cuda_version` in the [release manifest](release-manifest.md). The toolkit can differ by platform.

For example, the decode window products convert FP4 (E2M1) and FP8 (E4M3) to BF16 directly with CUDA 13.2 or newer
and through FP16 with 13.0 or 13.1. Switching between these paths requires a rebuild.

## The server's Python environment

The `python_env` target, part of every build, runs `uv sync --locked --inexact` on the source tree's `pyproject.toml` and
`uv.lock` with `UV_PROJECT_ENVIRONMENT` set to `BASALT_VENV_DIR` (default `<build>/.venv`): that environment gets the
packages `pyproject.toml` names at the versions `uv.lock` pins, and uv installs a Python 3.12-3.14 when the machine has none.
`basalt serve` runs the server with that interpreter. Packages added to the environment by hand are left in place. The
build runs it again after `pyproject.toml` or `uv.lock` changes, or when the environment is deleted.

uv is the one on `PATH`, or `-DBASALT_UV=/path/to/uv`. Without one, the configure downloads the uv release
`cmake/python_env.cmake` pins into the build folder and checks it against its SHA256. `-DBASALT_PYTHON_ENV=OFF` leaves the
environment to you (`uv sync` by hand, as for a release archive). `uv sync --group test` adds what the tests need.

## The CUDA libraries

The CUDA runtime is linked into every program. cuBLAS and cuBLASLt are loaded on first use, through one table of the
functions Basalt calls (`cmake/cublas.cmake`, `src/platform/cublas_library.cpp`): Linux asks the system loader for
`libcublas.so.13` (`LD_LIBRARY_PATH`, then the toolkit's library folder, which a source build writes into each program
as its RUNPATH, then the loader's cache), Windows looks beside `basalt.exe` and in each `PATH` directory for
`cublas64_13.dll`. `-DBASALT_CUDA_RUNPATH=OFF` leaves the RUNPATH out, as the release archives do. A program therefore starts without them; `basalt doctor` reports whether they load, and a run that
needs them without them stops with one line saying how to install them. A call to a cuBLAS function the table does not
hold fails to link: add it to the list in `src/platform/cublas_library.cpp`.

## What is in the repository

- `src/`, `include/`: the engine (`basalt`, `basalt-bench`, `basalt-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality suite (`quality_suite/`), the wikitext KLD gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Basalt uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/basalt/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## The generator

The release preset uses Ninja on Linux and Visual Studio on Windows. Its two steps also run alone, and take options:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

By hand (on Windows from a Developer prompt, [platforms](platforms.md#building-on-windows)):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

By hand, build with Ninja (`-G Ninja`; `ninja-build` on Debian and Ubuntu). `cmake --build build` then runs one compile a CPU thread
(Ninja's default; `-j <n>` sets another number), and a compile starts as soon as a thread is free: the libraries compile side by
side.

With Unix Makefiles, what CMake picks on Linux when `-G` is left out, a library's sources wait until every library it links is
built, so threads sit idle: the same all-models build takes about a third longer at the same `-j`. There `cmake --build build -j`
without a number puts no limit on the compiles that run at once, and the build can use more memory than the machine has (a
compile takes up to about 1 GB); give the number, as in `cmake --build build -j 16`.

The generator is fixed when a build folder is first configured: to change it, configure into a new folder or delete the old one.

## Building often

[ccache](https://ccache.dev) keeps compiled objects across build folders and worktrees; name it for all three languages:
`-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache`. Without a
launcher, GCC builds load the standard library from one precompiled header (`cmake/precompiled_header.cmake`); ccache cannot
see through it, so a launcher turns it off. Without one, files that belong together are also compiled as one
(`cmake/batches.cmake`), so a name that a file keeps to itself must not appear in its neighbours; `tools/check_batches.py
build` says which ones do.

## Without CUDA

`-DBASALT_CUDA=OFF` builds on a host with no CUDA toolkit, FreeBSD included, and makes a `basalt` that needs no NVIDIA library to
start. It runs Qwen4-35B-A3B on the Vulkan backend, through `basalt --model` and `basalt serve`, with the limits listed on
[its page](backends/vulkan.md); every other model is refused by name. The Vulkan backend needs the Vulkan headers and `glslc`, and the CPU expert
kernels Qwen4 uses. Where a build without CUDA has none for the processor, the configure stops and says so:

```sh
cmake -S . -B build-nocuda -DBASALT_CUDA=OFF -DBASALT_VULKAN=ON -DBASALT_PYTHON_ENV=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-nocuda -j 8 --target basalt
build-nocuda/bin/basalt --list-backends
```

On FreeBSD, `basalt serve` runs on the packaged Python with FreeBSD's own packages. Their versions may differ from `uv.lock`; a
warning names each difference at the start. A module that is missing stops the start, with the `pkg install` line that adds it:

```sh
pkg install python3 py312-numpy py312-Jinja2 py312-markupsafe py312-regex py312-pyyaml py312-tqdm py312-pillow py312-pypdf py312-psutil
```

## Optional host optimizations

These three settings are disabled by default and work independently on Linux with GCC for C, C++ and the nvcc host passes.
Each build folder holds its own `bin/`, so one source tree can have several. Replace `PACK` with the model file.

- `-DBASALT_HOST_TUNE=<cpu>` passes `-mtune=<cpu>` to C, C++ and the nvcc host compiler. For example, use
  `-DBASALT_HOST_TUNE=znver5` or `-DBASALT_HOST_TUNE=skylake`. CMake checks that all three accept the target.
  Tuning preserves the baseline ISA, per-file vector flags and runtime CPU checks. To restore the compiler default,
  reconfigure with `-DBASALT_HOST_TUNE=`.
- `-DBASALT_PGO=GENERATE` instruments C and C++ with thread-safe counters. Train on representative requests and
  reconfigure the same build folder with `-DBASALT_PGO=USE` to read its `pgo/` profiles. Keep the source, compiler,
  paths and other options fixed between stages. Use a fresh build folder when any of them change.

```sh
cmake -S . -B build-pgo -G Ninja -DBASALT_MODELS=mistral5 -DBASALT_PGO=GENERATE
cmake --build build-pgo --target basalt-bench
build-pgo/bin/basalt-bench --model PACK -t conv,struct,prose
cmake -S . -B build-pgo -DBASALT_PGO=USE
cmake --build build-pgo --target basalt-bench
```

- `-DBASALT_BOLT=ON` keeps relocations in `basalt` and adds two targets. Install `llvm-bolt` and its instrumentation
  runtime. The instrumented engine writes `basalt.fdata` in the build folder at exit. Train it in one session and
  optimize the same binary before rebuilding. The optimized copy leaves `<build>/bin/basalt` in place.

```sh
cmake -S . -B build-bolt -G Ninja -DBASALT_MODELS=mistral5 -DBASALT_BOLT=ON
cmake --build build-bolt --target basalt-bench bolt-instrument
build-bolt/bin/basalt-bench --engine build-bolt/bin/basalt-instrument --model PACK -t conv,struct,prose
cmake --build build-bolt --target bolt-optimize
build-bolt/bin/basalt-bench --engine build-bolt/bin/basalt-bolt --model PACK -t conv,struct,prose
```

To combine all three, add `-DBASALT_HOST_TUNE=znver5 -DBASALT_BOLT=ON` to the first PGO configure. After the `USE` build,
run the BOLT steps starting with the `bolt-instrument` build, replacing `build-bolt` with `build-pgo`.

## Building only some models

`-DBASALT_MODELS=<ids>` takes a semicolon list of architecture ids or `all` (the default). `all` includes new models
automatically and skips deprecated architectures. It can stand in a list: `"-DBASALT_MODELS=all;qwen35moe"` builds the default models and
Qwen3.6-35B-A3B. The release archives and the container image are built that way. Only selected adapters are registered. They can share libraries.
Use the IDs below. Selecting one ID includes all models in its row.

Qwen3.6-35B-A3B is deprecated. Use [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) or use a release, the container image or a build that
includes `qwen35moe` to run an existing pack. Both Qwen3.6-27B and Qwen3.8-27B still use `qwen35` in the default build.

| Model | Id |
| --- | --- |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | `qwen4exp` |
| DeepSeek-V4.1-Flash | `deepseek41` |
| Qwen3.6-27B, Qwen3.8-27B | `qwen35` |
| Qwen3.6-35B-A3B (deprecated, opt-in) | `qwen35moe` |
| Hy4-flash, Hy4.1-flash | `hy4flash` |
| Inkling 2 Mini | `inkling2` |
| ERNIE-5.5-Flash | `ernie55` |
| Gemma 4 | `gemma4` |
| GLM-5.3-Flash | `glm5next` |
| Mistral 5 Nano | `mistral5` |
| Muse Glimmer 1.5 | `museglimmer` |

```sh
cmake -S . -B build -DBASALT_MODELS=qwen4exp                  # Flash-Next and Qwen4-35B-A3B only
cmake -S . -B build -DBASALT_MODELS=deepseek41                # DeepSeek only
cmake -S . -B build -DBASALT_MODELS=qwen35                    # dense 27B models
cmake -S . -B build -DBASALT_MODELS=qwen35moe                 # Qwen3.6-35B-A3B only
cmake -S . -B build -DBASALT_MODELS=hy4flash                  # Hy4-flash and Hy4.1-flash
cmake -S . -B build -DBASALT_MODELS=inkling2                  # Inkling 2 Mini only
cmake -S . -B build -DBASALT_MODELS=ernie55                   # ERNIE-5.5-Flash only
cmake -S . -B build "-DBASALT_MODELS=qwen4exp;deepseek41"     # a list; quote the semicolon
```

For single-configuration generators, Basalt defaults to `Release` when no build type is set. Pass `-DCMAKE_BUILD_TYPE=Debug` to build with debug settings.

An unknown id or an empty value stops the configure and names the valid ids. A pack of a model the build left out fails at load with
`architecture is 'deepseek41', a Basalt model this build left out (built with BASALT_MODELS=qwen4exp); rebuild with cmake
-DBASALT_MODELS="qwen4exp;deepseek41" to load it`. The value is kept in the build folder's cache: to change it, pass the option again (`-DBASALT_MODELS=all` goes back to the defaults).

## The CPU expert kernels without CUDA (x86-64 and Arm64)

`-DBASALT_CUDA=OFF` builds the CPU expert kernels, the pool and their tests as the library `kernels_cpu_host` (cmake/kernels_cpu_host.cmake), for the
Vulkan backend's Qwen4 and the offload tests, where the host has no CUDA toolkit. On Arm64 it is the NEON set. On x86-64 (AMD64, `x86_64`; FreeBSD
says `amd64`) it is the engine build's `kernels_cpu`, file for file and flag for flag: every instruction set rung (AVX, AVX2, AVX-VNNI, AVX-512 with
and without VBMI) is its own file with its own flags, and the run-time probes (`cpu_avx2_ok`, `cpu_avxvnni_ok`, `cpu_avx512_ok`, ...) pick among them,
so one binary runs on a CPU with AVX2 only and uses more where there is more. Nothing outside the rung files is compiled with a rung's flags, so a CPU
without AVX-512 never executes an AVX-512 instruction. The compiler must take `-mavx512vbmi`, `-mavxvnni` and `-mavxvnniint8` (Clang 16 or GCC 13 or later);
configure says so when it does not. The tests are named `x86host_*` (`ctest -R x86host`); a rung the CPU lacks is a skip (77), not a failure, and
`x86host_cpu_rungs` prints which rungs this machine has. `x86host_sources_test` keeps the host library's source list and flags equal to the engine's.

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Python tests: `uv sync --group test`, then `.venv/bin/python -m pytest -q` from the repository root. `pytest.ini` names `serve/tests` and `tools`, so the server, tool, converter and migration tests run in one pass. CTest runs drivers that take a native executable as an argument.
- Tokenizer parity: register `tokenizer_parity` with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

A tail over-read is a read past the last byte a tensor owns, and the driver hands out device memory in slabs, so a plain
`compute-sanitizer --tool memcheck` misses one that lands in a neighbouring allocation's bytes. `tools/run_sanitizer.sh`
runs a parity test under `--tool memcheck --padding 65536`, which puts a guard band after every allocation, and first
runs two controls that plant an over-read and must fault: without them a green run proves nothing. The sanitizer returns
the target's own exit status, so the gate reads the error count the sanitizer prints as well: a target that trips an
over-read and still exits 0 is not a pass.

`basalt-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
