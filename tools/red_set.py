#!/usr/bin/env python3
"""tools/red_set.py - the runner of the red set: the tests that stand for the rows of the Vulkan coverage matrix
that are missing.

The red set lives in tests/red/, one folder per red test, found by its place and never by a shared list. Each entry
holds an entry.json: the rows of the matrix it stands for, the reason code it reports and the program that runs it.

The reason codes are a fixed list, here:

    symbol-absent   the operation is not there at all
    op-absent       the operation is there but the backend does not do it
    flag-refused    the program refuses the flag by name
    form-refused    the program refuses the form (a cache, a weight or a pack) by name
    wrong-value     the program answers, with the wrong value
    too-slow        the program answers, slower than the reference
    not-supported   the program says the input is not supported

Every entry runs five times:

    the program as it is   it must fail its assertion and report its code: that is what makes it red
    the right fake         it must pass: the check is not wrong
    the wrong fake         it must fail: the check can fail
    the lazy fake          it must fail: the check is not a reading of a flag, a word or a constant
    the control            it must pass: the same check reaches its end on the real path

The lazy fake takes the setting and does nothing about it: it takes the cache form and stores another one, it takes the
requests and runs them one after the other, it takes the rope flags and rotates with the trained angles, it opens the
pack and computes with the wrong experts. An entry without a lazy run is an error: a check that only sees the setting
accepted would turn green the moment somebody changed a constant.

The control is the program as it is, the same class, the same calls and the same check, with the neighbouring setting
that works today: the requests the backend runs at once, the cache form it runs, the factor that changes nothing, the
experts it reads, the two runs it captured. An entry without a control run is an error, and the runner fails when the
control fails or skips where the program as it is does not.

The runner exits 0 only when all five hold for every entry. It fails when an entry passes against the program as
it is (the feature is there: move the test to the normal suite and update the matrix), when the code is another
one, when the lazy fake passes, when the control fails, and when a test cannot be built or run. An entry that needs a
GPU or a pack says so and still runs its fakes; the runner prints how many entries ran against the real program and
how many did not, and never counts the second as red. A run that skips is accepted only when the entry names the
thing that is missing: an entry that needs nothing and skips is a problem, for a skip that names nothing would keep
the set green for ever.

THE CODE OF A RUN.  A run reports the code of the entry in the word right after RED. The runner reads that word and
no other: a run that failed for another reason (the device lost, no memory, a broken pack) prints "RED unexpected: "
and its text, and the runner refuses the entry. A run that ended by a signal is not a run that failed its check: the
runner refuses it too.

A RUN THAT CONTRADICTS ITSELF.  A run that says RED and exits 0 says the check failed and that it did not; a run that
exits with a failure and says nothing about RED failed for another reason and not for its check. Neither is a run the
runner can read, and the runner refuses the entry: the code of a run is what the run says and what it does, and a run
that says one thing and does another says nothing.

THE ENVIRONMENT OF A RUN.  The runner makes a folder of this run alone and hands it over by name (BASALT_RED_RUN_DIR):
the files of an entry's runs lie in it, so a run never reads the files of an earlier run or of another run at the
same time. An entry that asks for a card does not get the set's software driver: the runner clears the settings that
name it, so the entry runs on the machine's own driver.

    python3 tools/red_set.py --build-dir BUILD [--tests DIR] [--only NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

CODES = ("symbol-absent", "op-absent", "flag-refused", "form-refused", "wrong-value", "too-slow", "not-supported")
SUBJECTS = ("real", "right", "wrong", "lazy", "control")
NEEDS = ("none", "gpu", "pack", "gpu and a pack")
SKIP_STATUS = 77
# The settings that name the driver of this set: an entry that asks for a card does not get them.
DRIVER_VARS = ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT", "LD_LIBRARY_PATH")
# The name the runner hands the folder of its own run over by.
RUN_DIR_VAR = "BASALT_RED_RUN_DIR"


class Entry:
    """One red test: its place, its rows, its code and the program that runs it."""

    path = ""
    rows: list[str] = []
    code = ""
    needs = "none"
    binary = ""
    subjects: list[str] = []

    def __repr__(self) -> str:
        return f"<Entry {self.path} {self.code}>"


def read_entry(path: Path, root: Path) -> Entry:
    """One entry: the folder's entry.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = Entry.__new__(Entry)
    entry.path = path.parent.relative_to(root).as_posix()
    entry.rows = [str(row) for row in data.get("rows", [])]
    entry.code = str(data.get("code", ""))
    entry.needs = str(data.get("needs", "none"))
    entry.binary = str(data.get("binary", ""))
    entry.subjects = [str(one) for one in data.get("subjects", SUBJECTS[:3])]
    return entry


def find_entries(tests: Path, root: Path) -> list[Entry]:
    """Every entry of the red set, by its place."""
    out = []
    for manifest in sorted(tests.rglob("entry.json")):
        out.append(read_entry(manifest, root))
    return out


def run(binary: Path, subject: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """The program of an entry, run against one subject."""
    if subject not in SUBJECTS:
        raise ValueError(f"{subject} is not one of {', '.join(SUBJECTS)}")
    return subprocess.run([str(binary), f"--subject={subject}"], capture_output=True, text=True, timeout=1800, env=env)


def the_code(output: str) -> str:
    """The code a run reported: the word right after RED, and no other word of the line."""
    for line in output.splitlines():
        if not line.startswith("RED "):
            continue
        rest = line[len("RED "):].lstrip()
        if not rest:
            continue
        word = rest.split(None, 1)[0]
        return word[:-1] if word.endswith(":") else word
    return ""


def the_failure(output: str) -> str:
    """The line a run failed with: the one that says RED, or the first of what it said."""
    for line in output.splitlines():
        if line.startswith("RED "):
            return line.strip()
    return output.strip()[:200]


def died_by_signal(done: subprocess.CompletedProcess) -> bool:
    """Whether the program ended by a signal: a run that died is not a run that failed its check."""
    return done.returncode < 0


def contradicts_itself(done: subprocess.CompletedProcess) -> str:
    """The words of a run that contradicts itself: it says RED and exits 0, or it fails and says nothing about RED.

    A run that says RED and exits 0 says the check failed and that it did not. A run that exits with a failure and
    says nothing about RED failed for another reason (the device was lost, no memory, a broken pack) and not for its
    check. Neither is a run the runner can read: the code of a run is what the run says and what it does, and a run
    that says one thing and does another says nothing.
    """
    output = done.stdout + done.stderr
    code = the_code(output)
    if done.returncode == 0 and code:
        return f"it says 'RED {code}' and exits 0"
    if done.returncode == SKIP_STATUS and code:
        return f"it says 'RED {code}' and exits with the status of a skip"
    if done.returncode != 0 and done.returncode != SKIP_STATUS and not code:
        return "it fails and says nothing about RED"
    return ""


def with_contradiction(message: str, done: subprocess.CompletedProcess) -> str:
    """The message of a problem, with the words of a run that contradicts itself."""
    contradiction = contradicts_itself(done)
    if not contradiction:
        return message
    return f"{message}: it contradicts itself: {contradiction}"


def the_run_dir(build_dir: Path) -> Path:
    """The folder of this run alone: the files of the runs of an entry lie in it, and no other run's files are ever
    read."""
    folder = build_dir / "red-set-runs" / f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def the_env(entry: Entry, run_dir: Path) -> dict[str, str]:
    """The environment a run of an entry gets: the folder of this run, and the machine's own driver where the entry
    asks for a card."""
    env = dict(os.environ)
    env[RUN_DIR_VAR] = str(run_dir)
    if "gpu" in entry.needs:
        for name in DRIVER_VARS:
            env.pop(name, None)
    return env


def check_lazy(entry: Entry, binary: Path, env: dict[str, str]) -> list[str]:
    """The problems of the lazy run: the fourth run every entry must have.

    The lazy fake takes the setting and does nothing about it. The check must fail on it: a check that only sees a
    flag, a word or a constant accepted would turn green the moment somebody changed that constant.
    """
    if "lazy" not in entry.subjects:
        return [f"{entry.path}: the entry has no lazy run: a check that only sees the setting accepted would turn "
                "green the moment somebody changed a constant"]
    try:
        lazy = run(binary, "lazy", env)
    except (OSError, subprocess.SubprocessError) as error:
        return [f"{entry.path}: the program cannot run against the lazy fake: {error}"]
    if died_by_signal(lazy):
        return [f"{entry.path}: the lazy fake ended by a signal ({-lazy.returncode}): a run that died is not a run "
                "that failed the check"]
    if lazy.returncode == 0:
        return [with_contradiction(f"{entry.path}: the lazy fake passes: the check cannot tell a lazy subject from a "
                                   "right one", lazy)]
    return failed_check(entry, "lazy", lazy)


def failed_check(entry: Entry, subject: str, done: subprocess.CompletedProcess) -> list[str]:
    """The problem of a fake that has to fail the check and did not say so: it ended with an error of its own, skipped,
    or named a code that is none."""
    output = done.stdout + done.stderr
    if done.returncode != SKIP_STATUS and the_code(output) in CODES:
        return []
    return [with_contradiction(f"{entry.path}: the {subject} fake does not fail the check: {the_failure(output)}", done)]


def check_control(entry: Entry, binary: Path, env: dict[str, str], real_skipped: bool) -> list[str]:
    """The problems of the control run: the fifth run every entry must have.

    The control is the program as it is with the neighbouring setting that works today: it must pass, so the real path
    reaches the end of the check. A control that fails says the check cannot be reached on the real path; a control
    that skips where the program as it is did not says the same.
    """
    if "control" not in entry.subjects:
        return [f"{entry.path}: the entry has no control run: the real path is never shown to reach the end of the check"]
    try:
        control = run(binary, "control", env)
    except (OSError, subprocess.SubprocessError) as error:
        return [f"{entry.path}: the program cannot run against the control: {error}"]
    if control.returncode == SKIP_STATUS and not contradicts_itself(control):
        if real_skipped:
            return []
        return [f"{entry.path}: the control skips where the program as it is does not: the real path is never shown to "
                "reach the end of the check"]
    if died_by_signal(control):
        return [f"{entry.path}: the control ended by a signal ({-control.returncode}): a run that died is not a run "
                "that reached the end of the check"]
    if control.returncode != 0:
        return [with_contradiction(f"{entry.path}: the control fails: the real path does not reach the end of the "
                                   f"check: {the_failure(control.stdout + control.stderr)}", control)]
    contradiction = contradicts_itself(control)
    if contradiction:
        return [f"{entry.path}: the control contradicts itself: {contradiction}"]
    return []


def check_entry(entry: Entry, binary: Path, env: dict[str, str]) -> tuple[list[str], bool, bool]:
    """The problems of one entry, whether it ran against the real program, and whether it is red."""
    if entry.code not in CODES:
        return [f"{entry.path}: the code {entry.code!r} is not one of {', '.join(CODES)}"], False, False
    if entry.needs not in NEEDS:
        return [f"{entry.path}: the need {entry.needs!r} is not one of {', '.join(NEEDS)}"], False, False
    if not binary.is_file():
        return [f"{entry.path}: the program {entry.binary} is not built; the entry cannot run"], False, False
    try:
        real = run(binary, "real", env)
    except (OSError, subprocess.SubprocessError) as error:
        return [f"{entry.path}: the program cannot run: {error}"], False, False
    problems, ran, red = check_real(entry, real)
    problems += check_fakes(entry, binary, env)
    problems += check_lazy(entry, binary, env)
    problems += check_control(entry, binary, env, not ran)
    return problems, ran, red


def check_real(entry: Entry, real: subprocess.CompletedProcess) -> tuple[list[str], bool, bool]:
    """The run against the program as it is: its problems, whether it ran, and whether it is red."""
    if real.returncode == SKIP_STATUS and not contradicts_itself(real):
        if entry.needs == "none":
            return ([f"{entry.path}: it skips where it needs nothing: a skip is a problem unless the entry names the "
                     "thing that is missing"], False, False)
        return [], False, False
    if died_by_signal(real):
        return ([f"{entry.path}: it ended by a signal ({-real.returncode}): a run that died is not a run that failed "
                 "its check"], True, False)
    contradiction = contradicts_itself(real)
    if contradiction:
        # the run says one thing and does another: the runner cannot say what it means, so it says that
        return ([f"{entry.path}: it contradicts itself: {contradiction}"], True, False)
    if real.returncode == 0:
        return ([f"{entry.path}: it passes against the program as it is: "
                 "move it to the normal suite and update the matrix"], True, False)
    code = the_code(real.stdout + real.stderr)
    if code != entry.code:
        return ([f"{entry.path}: it is red, but not with the code {entry.code}: "
                 f"{the_failure(real.stdout + real.stderr)}"], True, False)
    return [], True, True


def fake_problems(entry: Entry, subject: str, passes: bool, done: subprocess.CompletedProcess) -> list[str]:
    """The problems of one run of a fake that is to pass (the right one) or to fail (the wrong one)."""
    if died_by_signal(done):
        return [f"{entry.path}: the {subject} fake ended by a signal ({-done.returncode}): a run that died is "
                "not a run that failed its check"]
    if passes and done.returncode != 0:
        return [with_contradiction(f"{entry.path}: the right fake fails: the check cannot pass", done)]
    if passes:
        contradiction = contradicts_itself(done)
        return [f"{entry.path}: the right fake contradicts itself: {contradiction}"] if contradiction else []
    if done.returncode == 0:
        return [with_contradiction(f"{entry.path}: the wrong fake passes: the check cannot fail", done)]
    return failed_check(entry, subject, done)


def check_fakes(entry: Entry, binary: Path, env: dict[str, str]) -> list[str]:
    """The right fake and the wrong fake: the check can pass, and the check can fail."""
    out = []
    for subject, passes in (("right", True), ("wrong", False)):
        try:
            done = run(binary, subject, env)
        except (OSError, subprocess.SubprocessError) as error:
            out.append(f"{entry.path}: the program cannot run against the {subject} fake: {error}")
            continue
        out += fake_problems(entry, subject, passes, done)
    return out


def parse_args() -> argparse.Namespace:
    """The runner's own arguments."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, help="the build directory the red programs are in")
    ap.add_argument("--tests", default=None, help="the red set's folder (tests/red)")
    ap.add_argument("--only", default=None, help="one entry's place, to run that one alone")
    return ap.parse_args()


def the_entries(tests: Path, root: Path, only: str | None) -> list[Entry]:
    """The entries the run covers: every entry of the red set, or the one that was asked for."""
    entries = find_entries(tests, root)
    if only:
        entries = [e for e in entries if e.path == only or e.path.endswith("/" + only)]
    return entries


def the_state(is_red: bool, ran_against: bool) -> str:
    """What the runner says about one entry: red, not red, or not run against the real program."""
    if is_red:
        return "red"
    if not ran_against:
        return "not run against the real program"
    return "not red"


def main() -> int:
    """The runner: every entry of the red set, what each answered, and whether the set is red."""
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    tests = Path(args.tests) if args.tests else root / "tests" / "red"
    entries = the_entries(tests, root, args.only)
    if not entries:
        print(f"red set: no entry under {tests}", file=sys.stderr)
        return 2
    build = Path(args.build_dir)
    run_dir = the_run_dir(build)
    problems, ran, skipped, red = [], 0, 0, 0
    for entry in entries:
        env = the_env(entry, run_dir)
        found, ran_against, is_red = check_entry(entry, build / entry.binary, env)
        problems += found
        if ran_against:
            ran += 1
        else:
            skipped += 1
        if is_red:
            red += 1
        print(f"{entry.path}: {entry.code}: {the_state(is_red, ran_against)}")
    for line in problems:
        print(f"red set: {line}", file=sys.stderr)
    print(f"red set: {len(entries)} entries; {ran} ran against the real program, {skipped} did not; {red} are red")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
