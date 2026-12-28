#!/usr/bin/env python3
"""tools/check_host_only.py - the build without CUDA builds what the CUDA build builds, for each target that both define.

The build without CUDA has its own source lists. A file that upstream or a commit here adds to the CUDA build's list of such a target
is missing in the other one until somebody builds without CUDA. This fails on every source of a shared target that is neither in
cmake/host_only.cmake nor in EXCEPTIONS below, and on an exception that no longer applies.

The program of that build (cmake/program_host.cmake) puts the sources of several CUDA libraries into one of its own, so there the
libraries are known by their sources: a CUDA library that shares one with the program must be there whole, less PROGRAM_EXCEPTIONS,
or be named in TAKEN_IN_PART with the reason. An entry of either that no longer applies fails too.

    python3 tools/check_host_only.py [ROOT]      ROOT defaults to the repository; exit 0 when the lists agree
"""
import pathlib
import re
import sys

HOST_ONLY = "cmake/host_only.cmake"
PROGRAM = "cmake/program_host.cmake"
OTHERS = ("CMakeLists.txt", "cmake/*.cmake", "src/**/*.cmake")
# (target, source) the build without CUDA leaves out on purpose, and why
EXCEPTIONS = {
    ("spec", "src/spec/draft_vocab.cpp"): "only the engine and the test spec_draft_vocab_test use it, and both are built with CUDA alone",
}
# the same for the program: the sources of a library it takes whole otherwise
PROGRAM_EXCEPTIONS = {
    ("basalt", "src/program/cli/gpu.cpp"): "the CUDA cards' part; src/program/no_cuda.cpp stands in",
    ("engine_session", "src/program/auto_plan.cpp"): "the plan of a CUDA start",
    ("engine_session", "src/program/engine_session.cpp"): "basalt-bench's child process, and the bench is not built without CUDA",
    ("model", "src/model/batch_driver.cpp"): "the batch driver runs on CUDA streams and graphs",
    ("model", "src/model/start.cpp"): "the start that loads a CUDA model",
}
# CUDA libraries the program takes single files of: a new source of theirs is not looked at, a missing one stops the link by name
TAKEN_IN_PART = {
    "core": "the CUDA runtime layer; the program has its host range lock alone",
    "model_qwen4exp": "the engine; the program has the adapter's face and its flags",
    "tiers": "the engine's expert tiers; the program has the conversation store",
}
COMMAND = re.compile(r"\b(add_library|add_executable|target_sources)\s*\(")
NAME = re.compile(r"[\w.-]+")
COMMENT = re.compile(r"#[^\n]*")
BETWEEN = re.compile(r"[^\w./-]")
SOURCES = (".cpp", ".cu", ".c")


def commands(text):
    """(command, target, the rest of its words) of each command that makes a target; one whose name is a variable is not read."""
    text = COMMENT.sub("", text)
    for command in COMMAND.finditer(text):
        words = text[command.end():max(text.find(")", command.end()), command.end())].split(maxsplit=1)
        if len(words) == 2 and NAME.fullmatch(words[0]):
            yield command.group(1), words[0], words[1]


def targets(text):
    """{target: its sources} of one CMake file."""
    found = {}
    for _, name, rest in commands(text):
        found.setdefault(name, set()).update(word for word in BETWEEN.split(rest) if word.endswith(SOURCES))
    return found


def cuda_files(root):
    return sorted({p for pattern in OTHERS for p in root.glob(pattern)} - {root / HOST_ONLY, root / PROGRAM})


def cuda_targets(root):
    found = {}
    for path in cuda_files(root):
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


def shared_libraries(root, listed):
    """{CUDA library, or the program itself: its sources} for those that have a source among `listed`."""
    libraries = {name for path in cuda_files(root) for kind, name, _ in commands(path.read_text(encoding="utf-8")) if kind == "add_library"}
    found = {}
    for name, sources in cuda_targets(root).items():
        sources = {re.sub(r"^/(?:\.\./)+", "", source) for source in sources}   # what a file under cmake/ names from its own folder
        if name in libraries | {"basalt"} and sources & listed:
            found[name] = sources
    return found


def program_problems(root, exceptions=None, in_part=None):
    exceptions = PROGRAM_EXCEPTIONS if exceptions is None else exceptions
    in_part = TAKEN_IN_PART if in_part is None else in_part
    if not (root / PROGRAM).exists():
        return []
    program = set().union(*targets((root / PROGRAM).read_text(encoding="utf-8")).values())
    listed = program | set().union(*targets((root / HOST_ONLY).read_text(encoding="utf-8")).values())
    shared = shared_libraries(root, program)
    missing = {(name, source) for name, sources in shared.items() if name not in in_part for source in sources - listed}
    out = ["%s: %s is in the CUDA build and not in %s" % (name, source, PROGRAM) for name, source in sorted(missing - set(exceptions))]
    out += ["%s: the program's exception for %s no longer applies" % (name, source) for name, source in sorted(set(exceptions) - missing)]
    return out + ["%s: named as taken in part, and the program has none of its sources" % name for name in sorted(set(in_part) - set(shared))]


def main(argv):
    root = pathlib.Path(argv[0]).resolve() if argv else pathlib.Path(__file__).resolve().parent.parent
    found = problems(root) + program_problems(root)
    print("\n".join(found) if found else "host-only build: its source lists agree with the CUDA build's")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
