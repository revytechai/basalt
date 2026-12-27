#!/usr/bin/env python3
"""tools/check_host_only.py - cmake/host_only.cmake builds what the CUDA build builds, for each target that both define.

The build without CUDA has its own source lists. A file that upstream or a commit here adds to the CUDA build's list of such a target
is missing in the other one until somebody builds without CUDA. This fails on every source of a shared target that is neither in
cmake/host_only.cmake nor in EXCEPTIONS below, and on an exception that no longer applies.

    python3 tools/check_host_only.py [ROOT]      ROOT defaults to the repository; exit 0 when the lists agree
"""
import pathlib
import re
import sys

HOST_ONLY = "cmake/host_only.cmake"
OTHERS = ("CMakeLists.txt", "cmake/*.cmake", "src/**/*.cmake")
# (target, source) the build without CUDA leaves out on purpose, and why
EXCEPTIONS = {
    ("spec", "src/spec/draft_vocab.cpp"): "only the engine and the test spec_draft_vocab_test use it, and both are built with CUDA alone",
}
COMMAND = re.compile(r"\b(?:add_library|add_executable|target_sources)\s*\(\s*([\w.-]+)\s([^)]*)\)")
WORD = re.compile(r"[\w./-]+")
SOURCE_SUFFIXES = (".cpp", ".cu", ".c")


def targets(text):
    """{target: its sources} of one CMake file; a target whose name is a variable is not read."""
    found = {}
    for name, rest in COMMAND.findall(re.sub(r"#[^\n]*", "", text)):
        found.setdefault(name, set()).update(word for word in WORD.findall(rest) if word.endswith(SOURCE_SUFFIXES))
    return found


def cuda_targets(root):
    found = {}
    for path in sorted({p for pattern in OTHERS for p in root.glob(pattern)} - {root / HOST_ONLY}):
        for name, sources in targets(path.read_text(encoding="utf-8")).items():
            found.setdefault(name, set()).update(sources)
    return found


def problems(root, exceptions=None):
    exceptions = EXCEPTIONS if exceptions is None else exceptions
    host, cuda = targets((root / HOST_ONLY).read_text(encoding="utf-8")), cuda_targets(root)
    missing = {(name, source) for name in host for source in cuda.get(name, set()) - host[name]}
    out = ["%s: %s is in the CUDA build and not in %s" % (name, source, HOST_ONLY) for name, source in sorted(missing - set(exceptions))]
    out += ["%s: the exception for %s no longer applies" % (name, source) for name, source in sorted(set(exceptions) - missing)]
    return out


def main(argv):
    root = pathlib.Path(argv[0]).resolve() if argv else pathlib.Path(__file__).resolve().parent.parent
    found = problems(root)
    print("\n".join(found) if found else "host-only build: its source lists agree with the CUDA build's")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
