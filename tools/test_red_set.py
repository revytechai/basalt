#!/usr/bin/env python3
"""tools/test_red_set.py - the runner's own tests: every failure it can report, with the fault planted.

    python3 -m pytest tools/test_red_set.py
"""
import importlib.util
import os
import shlex
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("red_set_runner", ROOT / "tools" / "red_set.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def program(tmp_path, exits=None, code="flag-refused", name="fake_red_test", signal=None, says=None):
    """A program that answers the five subjects as the case says.

    `exits` names the subjects whose exit status is not the default one: the program as it is fails, the right fake
    passes, the wrong and the lazy ones fail and the control passes.

    A subject that ends with the status of a skip says what it needs, as a program of the set does.

    `says` names the subjects that say another line than their own before they exit (empty: they say nothing), and
    `signal` is the signal the program as it is dies of.
    """
    answers = {"real": 1, "right": 0, "wrong": 1, "lazy": 1, "control": 0}
    answers.update(exits or {})
    lines = {"real": f"RED {code}: the check failed", "right": "", "wrong": "RED wrong-value: the wrong fake",
             "lazy": f"RED {code}: the lazy fake does nothing about it", "control": ""}
    lines.update({subject: "SKIP needs a GPU" for subject, status in answers.items() if status == runner.SKIP_STATUS})
    lines.update(says or {})
    ends = {subject: f"exit {status}" for subject, status in answers.items()}
    if signal is not None:
        ends["real"] = f"kill -{signal} $$"
    cases = "".join(f"  --subject={subject}) {f'echo {shlex.quote(line)}; ' if line else ''}{ends[subject]};;\n"
                    for subject, line in lines.items())
    path = tmp_path / name
    path.write_text(f'#!/bin/sh\ncase "$1" in\n{cases}esac\nexit 1\n', encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


def entry(code="flag-refused", binary="fake_red_test", subjects=None, needs="none"):
    """One entry of the red set."""
    made = runner.Entry()
    made.path = "tests/red/flag-engine/rope-scaling"
    made.rows = ["flag-engine:rope-scaling"]
    made.code = code
    made.needs = needs
    made.binary = binary
    made.subjects = list(subjects) if subjects is not None else ["real", "right", "wrong", "lazy", "control"]
    return made


def the_env(made=None, run_dir=None):
    """The environment a run of an entry gets."""
    return runner.the_env(made if made is not None else entry(), run_dir if run_dir is not None else Path("/run"))


def check(made, binary):
    """The problems of one entry, with the environment its runs get."""
    return runner.check_entry(made, binary, the_env(made))


def test_an_entry_that_passes_against_the_program_as_it_is_is_named(tmp_path):
    binary = program(tmp_path, exits={"real": 0}, says={"real": "ok: the check passed"})
    found, ran, _red = check(entry(), binary)
    assert ran, found
    assert any("move it to the normal suite" in line for line in found), found


def test_a_run_against_the_program_as_it_is_that_says_red_and_exits_zero_is_named(tmp_path):
    binary = program(tmp_path, exits={"real": 0})
    found, ran, _red = check(entry(), binary)
    assert ran, found
    assert any("it contradicts itself" in line for line in found), found
    assert not _red, found


def test_a_run_that_fails_without_saying_red_is_named(tmp_path):
    binary = program(tmp_path, says={"real": "the device was lost"})
    found, ran, _red = check(entry(), binary)
    assert ran, found
    assert any("it contradicts itself" in line for line in found), found
    assert not _red, found


def test_a_right_fake_that_says_red_and_exits_zero_is_named(tmp_path):
    binary = program(tmp_path, says={"right": "RED wrong-value: the right fake"})
    found, _ran, _red = check(entry(), binary)
    assert any("the right fake contradicts itself" in line for line in found), found


def test_a_wrong_fake_that_fails_without_saying_red_is_named(tmp_path):
    binary = program(tmp_path, says={"wrong": "the device was lost"})
    found, _ran, _red = check(entry(), binary)
    assert any("the wrong fake does not fail the check" in line for line in found), found
    assert any("contradicts itself" in line for line in found), found


def test_a_control_that_says_red_and_exits_zero_is_named(tmp_path):
    binary = program(tmp_path, says={"control": "RED wrong-value: the control"})
    found, _ran, _red = check(entry(), binary)
    assert any("the control contradicts itself" in line for line in found), found


def test_an_entry_that_is_red_with_another_code_is_named(tmp_path):
    binary = program(tmp_path, code="op-absent")
    found, ran, _red = check(entry(), binary)
    assert ran, found
    assert any("not with the code flag-refused" in line for line in found), found


def test_a_code_that_is_only_mentioned_in_the_text_is_not_taken(tmp_path):
    binary = program(tmp_path, says={"real": "RED unexpected: the device was lost (flag-refused is not this one)"})
    found, ran, _red = check(entry(), binary)
    assert ran, found
    assert any("not with the code flag-refused" in line for line in found), found
    assert not _red, found


def test_a_program_that_ended_by_a_signal_is_not_taken(tmp_path):
    binary = program(tmp_path, signal="TERM")
    found, ran, _red = check(entry(), binary)
    assert any("ended by a signal" in line for line in found), found
    assert not _red, found


def test_an_entry_whose_wrong_fake_passes_is_named(tmp_path):
    binary = program(tmp_path, exits={"wrong": 0})
    found, _ran, _red = check(entry(), binary)
    assert any("the wrong fake passes" in line for line in found), found


def test_an_entry_whose_right_fake_fails_is_named(tmp_path):
    binary = program(tmp_path, exits={"right": 1})
    found, _ran, _red = check(entry(), binary)
    assert any("the right fake fails" in line for line in found), found


def test_an_entry_whose_program_is_not_built_is_named(tmp_path):
    found, ran, _red = check(entry(), tmp_path / "not_built")
    assert not ran, found
    assert any("is not built" in line for line in found), found


def test_an_entry_with_a_code_outside_the_list_is_named(tmp_path):
    binary = program(tmp_path)
    found, ran, _red = check(entry(code="because"), binary)
    assert not ran, found
    assert any("is not one of" in line for line in found), found


def test_an_entry_with_a_need_outside_the_list_is_named(tmp_path):
    binary = program(tmp_path)
    made = entry()
    made.needs = "a machine"
    found, ran, _red = check(made, binary)
    assert not ran, found
    assert any("is not one of" in line for line in found), found


def test_an_entry_that_needs_hardware_is_not_counted_as_red(tmp_path):
    binary = program(tmp_path, exits={"real": 77})
    found, ran, _red = check(entry(needs="gpu"), binary)
    assert not ran, found
    assert found == [], found


@pytest.mark.parametrize("subject", ["real", "right", "wrong", "lazy", "control"])
def test_a_run_that_says_red_and_ends_as_a_skip_contradicts_itself(tmp_path, subject):
    """An engine that breaks and skips must not vanish from the set."""
    binary = program(tmp_path, says={subject: "RED wrong-value: x"}, exits={subject: 77})
    found, _ran, _red = check(entry(needs="gpu"), binary)
    assert any("exits with the status of a skip" in line for line in found), found


def test_an_entry_that_skips_where_it_needs_nothing_is_named(tmp_path):
    binary = program(tmp_path, exits={"real": 77})
    found, ran, _red = check(entry(needs="none"), binary)
    assert not ran, found
    assert any("skips where it needs nothing" in line for line in found), found


def test_an_entry_whose_lazy_fake_passes_is_named(tmp_path):
    binary = program(tmp_path, exits={"lazy": 0})
    found, _ran, _red = check(entry(), binary)
    assert any("the lazy fake passes" in line for line in found), found


def test_an_entry_whose_lazy_fake_does_not_fail_the_check_is_named(tmp_path):
    binary = program(tmp_path, says={"lazy": ""})
    found, _ran, _red = check(entry(), binary)
    assert any("does not fail the check" in line for line in found), found


def test_an_entry_without_a_lazy_run_is_named(tmp_path):
    binary = program(tmp_path)
    made = entry(subjects=["real", "right", "wrong", "control"])
    found, _ran, _red = check(made, binary)
    assert any("no lazy run" in line for line in found), found


def test_an_entry_whose_control_fails_is_named(tmp_path):
    binary = program(tmp_path, exits={"control": 1})
    found, _ran, _red = check(entry(), binary)
    assert any("the control fails" in line for line in found), found


def test_an_entry_whose_control_skips_where_the_program_does_not_is_named(tmp_path):
    binary = program(tmp_path, exits={"control": 77})
    found, _ran, _red = check(entry(), binary)
    assert any("the control skips where the program as it is does not" in line for line in found), found


def test_an_entry_without_a_control_run_is_named(tmp_path):
    binary = program(tmp_path)
    made = entry(subjects=["real", "right", "wrong", "lazy"])
    found, _ran, _red = check(made, binary)
    assert any("no control run" in line for line in found), found


def test_an_entry_whose_control_skips_where_the_program_also_skips_is_accepted(tmp_path):
    binary = program(tmp_path, exits={"real": 77, "control": 77})
    found, ran, _red = check(entry(needs="gpu"), binary)
    assert found == [], found
    assert not ran, found


def test_an_entry_with_the_five_runs_is_accepted(tmp_path):
    binary = program(tmp_path)
    found, ran, red = check(entry(), binary)
    assert found == [], found
    assert ran, found
    assert red, found


def test_an_entry_that_asks_for_a_card_does_not_get_the_driver_of_the_set(monkeypatch):
    monkeypatch.setenv("VK_ICD_FILENAMES", "/the/set/driver.json")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/the/set/lib")
    assert "VK_ICD_FILENAMES" not in the_env(entry(needs="gpu"))
    assert "LD_LIBRARY_PATH" not in the_env(entry(needs="gpu"))
    assert the_env(entry(needs="none"))["VK_ICD_FILENAMES"] == "/the/set/driver.json"
    assert the_env(entry(needs="none"))["LD_LIBRARY_PATH"] == "/the/set/lib"


def test_the_folder_of_the_run_is_handed_over_by_name(tmp_path):
    folder = runner.the_run_dir(tmp_path)
    assert folder.is_dir()
    assert the_env(entry(), folder)[runner.RUN_DIR_VAR] == str(folder)


def test_two_runs_at_the_same_time_do_not_share_a_folder(tmp_path):
    first = runner.the_run_dir(tmp_path)
    second = runner.the_run_dir(tmp_path)
    assert first != second, (first, second)


def test_the_entries_of_this_repository_are_found_by_their_place(tmp_path):
    entries = runner.find_entries(ROOT / "tests" / "red", ROOT)
    assert sorted(entry.path for entry in entries) == sorted(
        one.parent.relative_to(ROOT).as_posix() for one in (ROOT / "tests" / "red").glob("*/*/entry.json"))
    assert entries
    for entry in entries:
        assert entry.code in runner.CODES, entry.code
        assert entry.rows, entry.path
        assert "lazy" in entry.subjects, entry.path
        assert "control" in entry.subjects, entry.path


def test_the_run_of_a_program_is_given_the_folder_and_nothing_else(tmp_path, monkeypatch):
    """The runner hands over the folder of its own run and clears the driver's settings of the set."""
    monkeypatch.setenv("VK_DRIVER_FILES", "/the/set/driver.json")
    env = the_env(entry(), tmp_path)
    assert env[runner.RUN_DIR_VAR] == str(tmp_path)
    assert env["VK_DRIVER_FILES"] == "/the/set/driver.json"
    assert os.environ.get("BASALT_RED_RUN_DIR") is None


@pytest.mark.parametrize("wrong_line, status", [("", 1), ("RED unexpected: the device was lost", 1), ("RED wrong-value: x", 77)])
def test_a_wrong_fake_that_does_not_fail_the_check_itself_is_a_problem(tmp_path, wrong_line, status):
    binary = program(tmp_path, says={"wrong": wrong_line}, exits={"wrong": status})
    problems, _, _ = runner.check_entry(entry(), binary, dict(os.environ))
    assert len(problems) == 1
    assert "the wrong fake does not fail the check" in problems[0]


def test_only_names_one_entry(tmp_path, monkeypatch):
    made = [entry(), entry()]
    made[0].path, made[1].path = "tests/red/kv/qwen4exp-nvfp4", "tests/red/slots/qwen4exp"
    monkeypatch.setattr(runner, "find_entries", lambda tests, root: made)
    assert [e.path for e in runner.the_entries(tmp_path, tmp_path, "qwen4exp")] == ["tests/red/slots/qwen4exp"]
    assert [e.path for e in runner.the_entries(tmp_path, tmp_path, "tests/red/kv/qwen4exp-nvfp4")] == ["tests/red/kv/qwen4exp-nvfp4"]
