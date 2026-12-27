#!/usr/bin/env bash
# Layering of the model adapters: shared code never includes a model, and one model never includes another.
# A model may include shared headers and its own files.
set -euo pipefail
cd "$(dirname "$0")/.."

status=0

# grep exits 0 with matches, 1 with none, above 1 when it failed (a folder that is not there, a pattern it refuses): a failure stops the check, it is not "nothing found".
# `raw=$(found ...)` ends the script when found does; the filters after it only drop lines.
found() {
  local rc=0 out
  out=$(grep "$@") || rc=$?
  if (( rc > 1 )); then
    echo "model layering: grep failed (exit ${rc}) on: $*; the check did not run" >&2
    exit 2
  fi
  printf '%s\n' "${out}"
}

# 1. shared code must not include a model. The composition root header (basalt/models/builtin.hpp, one
#    registration call) is the only models header a program main may include.
raw=$(found -rnE '#[[:space:]]*include[[:space:]]*"(models/|basalt/models/)' --include='*.[ch]pp' --include='*.cu' --include='*.cuh' src include)
hits=$(printf '%s\n' "${raw}" | grep -vE '^(src/models|include/basalt/models)/' | grep -vE 'basalt/models/builtin\.hpp' || true)
if [[ -n "${hits}" ]]; then
  echo "model layering: shared code includes a model:" >&2
  echo "${hits}" >&2
  status=1
fi
raw=$(found -rnE 'basalt/models/builtin\.hpp' src include)
hits=$(printf '%s\n' "${raw}" | grep -vE '^(src/models/|include/basalt/models/|src/program/|src/artifact/gguf_reader\.cpp)' || true)
if [[ -n "${hits}" ]]; then
  echo "model layering: only program mains include the composition root:" >&2
  echo "${hits}" >&2
  status=1
fi

# 2. a model includes only itself (plus shared code)
for dir in src/models/*/; do
  name=$(basename "${dir}")
  raw=$(found -rnE '#[[:space:]]*include[[:space:]]*"models/' "${dir}")
  hits=$(printf '%s\n' "${raw}" | grep -vE "\"models/${name}/" || true)
  if [[ -n "${hits}" ]]; then
    echo "model layering: model ${name} includes another model:" >&2
    echo "${hits}" >&2
    status=1
  fi
done

# 3. relative includes reach a model too
raw=$(found -rnE '#[[:space:]]*include[[:space:]]*"[^"]*\.\./[^"]*models/' --include='*.[ch]pp' --include='*.cu' --include='*.cuh' src include)
hits=$(printf '%s\n' "${raw}" | grep -vE '^(src/models|include/basalt/models)/' || true)
if [[ -n "${hits}" ]]; then
  echo "model layering: shared code includes a model by a relative path:" >&2
  echo "${hits}" >&2
  status=1
fi

# 4. CMake: shared libraries do not link a model library
hits=$(found -nE 'target_link_libraries\((core|engine|kernels|kernels_cpu|prefill|spec|model|platform|artifact)[[:space:]].*model_(qwen4exp|deepseek41)' CMakeLists.txt cmake/*.cmake)
hits=$(printf '%s' "${hits}" | grep -v '^$' || true)
if [[ -n "${hits}" ]]; then
  echo "model layering: a shared library links a model library:" >&2
  echo "${hits}" >&2
  status=1
fi

# 5. a model's host code lives in its own namespace
raw=$(found -rnE 'namespace basalt::program' --include='*.[ch]pp' src/models/qwen4exp include/basalt/models/qwen4exp)
hits=$(printf '%s\n' "${raw}" | grep -v 'shared_names.hpp' || true)
if [[ -n "${hits}" ]]; then
  echo "model layering: a model's code opens a shared namespace:" >&2
  echo "${hits}" >&2
  status=1
fi

# 6. qwen4exp's engine (decode/, the model_qwen4exp_engine library) does not reach up into its start (load/, the
#    model_qwen4exp library): model_qwen4exp links the engine after itself, so a test that links the engine alone or
#    through model_qwen4exp is left with the start's symbols undefined (remote_peer).
hits=$(found -rnE '#[[:space:]]*include[[:space:]]*"([^"]*/)?load/' --include='*.[ch]pp' --include='*.cu' --include='*.cuh' \
         src/models/qwen4exp/decode)
hits=$(printf '%s' "${hits}" | grep -v '^$' || true)
if [[ -n "${hits}" ]]; then
  echo "model layering: qwen4exp's engine includes its start (load/):" >&2
  echo "${hits}" >&2
  status=1
fi

# 7. targets, names and token ids: see the script
python3 tools/check_model_layering.py || status=1

exit ${status}
