"""The warm-format flag, key and notes of the converter against the C++ header, the man page and the usage text.
Plain unittest, like the other tests of this folder: ctest runs `python -m unittest discover -s tools/convert`, where pytest is not installed."""
import argparse
import contextlib
import io
import os
import pathlib
import re
import tempfile
import unittest

import warm_format as wf

HEADER = os.path.join(os.path.dirname(__file__), "..", "..", "src", "moe", "warm_format.hpp")


def header_text():
    with open(HEADER) as f:
        return f.read()


class _Ap:
    def error(self, msg):
        raise SystemExit(msg)


def _has_token(text, name):
    """name as a whole token: not part of a longer name (q2a-g32-fp8 inside q2a-g32-fp8-o0.5) or word."""
    return re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-]|\.\w)", text) is not None


def _run_convert(*args):
    import subprocess
    import sys
    return subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "convert.py"), *args],
                          capture_output=True, text=True, check=False)


class WarmFormat(unittest.TestCase):
    def test_names_and_key_match_the_cpp_header(self):
        text = header_text()
        body = text[text.index("inline const char* warm_format_name("):]
        body = body[:body.index("\n}\n")]
        names = set(re.findall(r'return "([a-z0-9.\-]+)";', body))
        assert names == set(wf.WARM_FORMAT_BYTES_PER_32)
        assert 'kWarmFormatKey = "%s"' % wf.WARM_FORMAT_KEY in text
        assert "kDefaultWarmFormat = WarmFormat::Q2aG32Fp8;" in text
        assert wf.DEFAULT_WARM_FORMAT == "q2a-g32-fp8"

    def test_bytes_per_32_match_the_cpp_table(self):
        table = dict((n, int(b)) for n, b in re.findall(r'\{"([a-z0-9.\-]+)", (\d+)\}', header_text()))
        assert table == wf.WARM_FORMAT_BYTES_PER_32

    def test_flag_default_and_choice(self):
        p = wf.add_warm_format_argument(argparse.ArgumentParser())
        assert p.parse_args([]).warm_format == "q2a-g32-fp8"
        assert p.parse_args(["--warm-format", "q3a-g32-fp8"]).warm_format == "q3a-g32-fp8"
        assert p.parse_args(["--warm-format", "none"]).warm_format == "none"

    def test_refusals(self):
        for bad in ["q2", "Q2A-G32-FP8", "", "q2a"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    wf.parse_warm_format(bad)
                p = wf.add_warm_format_argument(argparse.ArgumentParser())
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    p.parse_args(["--warm-format", bad])

    def test_metadata(self):
        assert wf.warm_format_metadata("q2a-g32-fp8-o0.5") == {"moe.warm_format": "q2a-g32-fp8-o0.5"}

    def test_flag_refusal_explains_q2(self):
        p = wf.add_warm_format_argument(argparse.ArgumentParser())
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            p.parse_args(["--warm-format", "q2"])
        assert "q2a-g32-fp8" in err.getvalue()

    def test_converter_flag_defaults_to_no_key(self):
        """The converter's flag has no default: no flag, no key, so the loader runs with no warm tier (lower precision
        is opt-in); --warm-format NAME records NAME, none included."""
        p = wf.add_warm_format_argument(argparse.ArgumentParser(), default=None)
        assert p.parse_args([]).warm_format is None
        kv = {"general.architecture": "ergo"}
        wf.apply_warm_format(kv, None)
        assert wf.WARM_FORMAT_KEY not in kv
        wf.apply_warm_format(kv, "q3a-g32-fp8")
        assert kv[wf.WARM_FORMAT_KEY] == "q3a-g32-fp8"
        wf.apply_warm_format(kv, "none")
        assert kv[wf.WARM_FORMAT_KEY] == "none"
        text = " ".join(p.format_help().split())   # argparse wraps to the terminal width
        assert "no default" in text
        assert "(default" not in text
        assert wf.DEFAULT_WARM_FORMAT in text

    def test_flag_only_where_a_loader_reads_the_key(self):
        """--warm-format goes with a model whose loader reads the key; anywhere else it is a usage error naming them."""
        wf.check_warm_format_target(argparse.Namespace(warm_format="q2a-g32-fp8"), _Ap(), "ergo", "a checkpoint of model_type ergo")
        wf.check_warm_format_target(argparse.Namespace(warm_format=None), _Ap(), "qwen3_5_moe",
                                    "a checkpoint of model_type qwen3_5_moe")
        asked, none_asked, ap = argparse.Namespace(warm_format="q2a-g32-fp8"), argparse.Namespace(warm_format="none"), _Ap()
        with self.assertRaisesRegex(SystemExit, r"reads moe.warm_format \(models that read it: ergo\); it was given a checkpoint "
                                                r"of model_type qwen3_5_moe; remove --warm-format"):
            wf.check_warm_format_target(asked, ap, "qwen3_5_moe", "a checkpoint of model_type qwen3_5_moe")
        with self.assertRaisesRegex(SystemExit, "remove --warm-format"):   # none records the key too, so it is refused too
            wf.check_warm_format_target(none_asked, ap, "qwen3_5_moe", "a checkpoint of model_type qwen3_5_moe")
        from_pack = argparse.Namespace(warm_format="none", sections_from="BASE.basalt")
        with self.assertRaisesRegex(SystemExit, "given --sections-from .*; remove --warm-format"):
            wf.check_warm_format_target(from_pack, ap, None, "--sections-from (an existing pack's sections)")

    def test_missing_checkpoint_is_told_to_add_one(self):
        asked, ap = argparse.Namespace(warm_format="q2a-g32-fp8"), _Ap()
        model_type, given = wf.warm_format_input(None, None, lambda d: "ergo")   # the words check_warm_format_target keys on
        with self.assertRaisesRegex(SystemExit, "add --checkpoint"):
            wf.check_warm_format_target(asked, ap, model_type, given)

    def test_untold_model_is_not_told_to_drop_the_flag(self):
        """When the model cannot be told, the flag may be right: the advice is to fix the checkpoint, not to drop it."""
        for given in ["a --checkpoint that is not a directory (/typo/ergo)",
                      "a checkpoint whose config.json cannot be read (Expecting value)"]:
            with self.subTest(given=given):
                asked, ap = argparse.Namespace(warm_format="q2a-g32-fp8"), _Ap()
                with self.assertRaisesRegex(SystemExit, "fix the checkpoint path or its config.json") as e:
                    wf.check_warm_format_target(asked, ap, None, given)
                assert "remove --warm-format" not in str(e.exception)
                assert "can be told" not in str(e.exception)
                assert "ergo" in str(e.exception)

    def test_recorded_note_only_for_a_format(self):
        assert wf.recorded_note(None) is None
        assert wf.recorded_note("none").startswith("recorded moe.warm_format=none; this pack has no warm tier")
        assert wf.recorded_note("none", dry_run=True).startswith("would record moe.warm_format=none")
        assert "convert without --warm-format" in wf.recorded_note("none")   # the way to leave the choice open
        assert "runs without a warm tier until a warm copy is written" in wf.recorded_note("q2a-g32-fp8")
        assert wf.recorded_note("q2a-g32-fp8").startswith("recorded moe.warm_format=q2a-g32-fp8")
        assert wf.recorded_note("q2a-g32-fp8", dry_run=True).startswith("would record ")

    def test_input_is_named_in_plain_words(self):
        """warm_format_input names what the flag was given with, and never raises for an unreadable config.json."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)

            def bad_config(_):
                raise ValueError("Expecting value: line 1 column 1")
            assert wf.warm_format_input(str(tmp_path), None, lambda d: "ergo") == ("ergo", "a checkpoint of model_type ergo")
            import convert
            (tmp_path / "config.json").write_text("[]")
            assert wf.warm_format_input(str(tmp_path), None, convert.checkpoint_model_type)[1].startswith("a checkpoint whose config.json")

            def buggy(_):
                raise AttributeError("a bug in the reader")
            with self.assertRaises(AttributeError):
                wf.warm_format_input(str(tmp_path), None, buggy)
            assert wf.warm_format_input(str(tmp_path), "BASE.basalt", lambda d: "ergo")[0] is None
            mt, given = wf.warm_format_input(str(tmp_path / "nope"), None, lambda d: "ergo")
            assert mt is None
            assert given == "a --checkpoint that is not a directory (%s)" % (tmp_path / "nope")
            assert wf.warm_format_input(None, None, lambda d: "ergo") == (None, "no --checkpoint")
            mt, given = wf.warm_format_input(str(tmp_path), None, bad_config)
            assert mt is None
            assert "config.json cannot be read (%s:" % (tmp_path / "config.json") in given   # the file is named, not only the error
            assert wf.warm_format_input(str(tmp_path), None, lambda d: None) == (None, "a checkpoint with no model_type in config.json")

    def test_docs_name_every_format(self):
        """The converter's man page and usage text list every warm format, so a new one cannot be left out of them."""
        root = os.path.join(os.path.dirname(__file__), "..", "..")
        with open(os.path.join(root, "man", "basalt-convert.1")) as f:
            man = f.read()
        with open(os.path.join(os.path.dirname(__file__), "convert.py")) as f:
            usage = f.read().split('"""')[1]
        man_entry = man[man.index(".It Fl -warm-format"):]
        man_entry = man_entry[:man_entry.index("\n.It ")]
        usage_entry = usage[usage.index("--warm-format NAME the"):]
        usage_entry = usage_entry[:usage_entry.index("\n\n")]
        usage_list = usage_entry[usage_entry.index("moe.warm_format:"):]
        usage_list = usage_list[:usage_list.index(";")]
        man_list = man_entry[man_entry.index("format:"):man_entry.index("Any other name")]
        man_names = re.findall(r"^\.Cm (\S+?)(?: [.,])?$", man_list, re.M)
        for name in wf.WARM_FORMAT_BYTES_PER_32:
            assert name in man_names, name
            assert _has_token(usage_list, name), name
        assert wf.DEFAULT_WARM_FORMAT in wf.WARM_FORMAT_BYTES_PER_32
        rec = re.search(r"^\.Cm " + re.escape(wf.DEFAULT_WARM_FORMAT) + r"\n\(recommended\)", man_list, re.M)
        assert rec, "the man page must put (recommended) right after the recommended format"
        assert (wf.DEFAULT_WARM_FORMAT + " (recommended)") in usage_list, "usage: (recommended) after the recommended format"
        for text in (man_entry, usage_entry):
            assert "how to choose" in " ".join(text.split()), "both texts point to basalt(5) for choosing a format"
        assert ".Fl -sections-from" in man_entry
        for text in (man_entry, usage_entry):
            assert "only records the choice" in " ".join(text.split())

    def test_token_match_tells_names_apart(self):
        assert not _has_token("q2a-g32-fp8-o0.5 only", "q2a-g32-fp8")
        assert _has_token("q2a-g32-fp8 (recommended), q2a-g32-fp8-o0.5", "q2a-g32-fp8")
        assert not _has_token("nonexistent", "none")
        assert _has_token(".Cm none .", "none")

    def test_main_refuses_the_flag_for_another_checkpoint_and_sections_from(self):
        """convert.py itself, before any build: a qwen3_5_moe checkpoint and --sections-from both get the usage error."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            ck = tmp_path / "q"
            ck.mkdir()
            (ck / "config.json").write_text('{"model_type": "qwen3_5_moe"}')
            out = str(tmp_path / "x.basalt")
            p = _run_convert("--checkpoint", str(ck), "--out", out, "--warm-format", "none")
            assert p.returncode == 2
            assert "model_type qwen3_5_moe; remove --warm-format" in p.stderr
            p = _run_convert("--sections-from", str(tmp_path / "base.basalt"), "--checkpoint", str(ck), "--out", out,
                             "--warm-format", "q3a-g32-fp8")
            assert p.returncode == 2
            assert "--sections-from" in p.stderr
            assert "remove --warm-format" in p.stderr


if __name__ == "__main__":
    unittest.main()
