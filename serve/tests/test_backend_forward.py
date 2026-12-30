"""The engine's own flags `backend`, `device` and `backend-allow-unpaired` (data/flags.toml: scope entry, forward) reach the engine's argument list
whichever way the user gives them: on the command line, in the config's engine section, or in a model's entry. `basalt serve --backend vulkan` that
started the engine without --backend would run on CUDA on a host that has it while the user believes the model runs on Vulkan."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.tests.test_grammar import ONE_CARD
from serve.util.text import ByteTokenizer

FLAGS = ("--grammar", "--kv", "--backend", "--device", "--backend-allow-unpaired")


def engine_args(conf_doc, cli=()):
    """The arguments main() hands ProcessEngine for the config document and the command line (the engine start is stopped there)."""
    from serve import server
    seen = {}

    class Stop(Exception):
        pass

    def fake(binary, args, **kw):
        seen["args"] = list(args)
        raise Stop
    with tempfile.TemporaryDirectory() as d:
        eng = Path(d) / "eng"
        eng.write_bytes(b"")
        conf = Path(d) / "c.json"
        conf.write_text(json.dumps(conf_doc))
        (Path(d) / "m.basalt").write_bytes(b"")
        argv = ["x", "--config", str(conf), "--engine-bin", str(eng), "--port", "0", *cli]
        tokdir = Path(d) / "tok"
        tokdir.mkdir()
        (tokdir / "vocab.json").write_text("{}")
        (tokdir / "merges.txt").write_text("")
        (tokdir / "token_type.json").write_text("[]")
        def model_config(spec, engine_bin):
            # what serve.engine.modelfile.model_config makes of a spec: the model, then its engine words as given (the engine's parser lets a later flag win)
            return {"engine_bin": str(eng), "args": ["--model", spec.path, *spec.engine_words], "log": None,
                    "tokenizer": {n: (tokdir / n).read_bytes() for n in ("vocab.json", "merges.txt", "token_type.json")}}
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(server, "signal"), mock.patch.object(server, "serve"), \
                mock.patch("serve.engine.modelfile.model_config", side_effect=model_config), \
                mock.patch.dict(sys.modules, {"tokenizer": types.SimpleNamespace(Tokenizer=lambda *a, **k: ByteTokenizer())}), \
                mock.patch.object(server, "ProcessEngine", fake), \
                mock.patch.object(server, "engine_flags_of", return_value=set(FLAGS)), \
                mock.patch("serve.start_models.model_plan", return_value=ONE_CARD):
            try:
                server.main()
            except Stop:
                pass
    return seen["args"]


def last(args, flag):
    """The value the engine reads for `flag`: the last occurrence wins."""
    at = [i for i, w in enumerate(args) if w == flag]
    return args[at[-1] + 1] if at else None


class BackendFlagsReachTheEngine(unittest.TestCase):
    def test_nothing_given_the_engine_chooses(self):
        args = engine_args({"models": [{"model": "m.basalt"}]})
        for flag in ("--backend", "--device", "--backend-allow-unpaired"):
            self.assertNotIn(flag, args)

    def test_command_line(self):
        args = engine_args({"models": [{"model": "m.basalt"}]}, ["--backend", "vulkan", "--device", "1", "--backend-allow-unpaired"])
        self.assertEqual((last(args, "--backend"), last(args, "--device")), ("vulkan", "1"), args)
        self.assertIn("--backend-allow-unpaired", args)

    def test_engine_section_of_the_config(self):
        args = engine_args({"engine": {"backend": "vulkan", "device": "03:00.0", "backend-allow-unpaired": True}, "models": [{"model": "m.basalt"}]})
        self.assertEqual((last(args, "--backend"), last(args, "--device")), ("vulkan", "03:00.0"), args)
        self.assertIn("--backend-allow-unpaired", args)

    def test_model_entry(self):
        args = engine_args({"models": [{"model": "m.basalt", "backend": "vulkan", "device": "2", "backend-allow-unpaired": True}]})
        self.assertEqual((last(args, "--backend"), last(args, "--device")), ("vulkan", "2"), args)
        self.assertIn("--backend-allow-unpaired", args)

    def test_command_line_beats_the_file(self):
        args = engine_args({"engine": {"backend": "cuda", "device": "0"}, "models": [{"model": "m.basalt", "backend": "cuda"}]}, ["--backend", "vulkan", "--device", "3"])
        self.assertEqual((last(args, "--backend"), last(args, "--device")), ("vulkan", "3"), args)

    def test_a_false_switch_is_not_forwarded(self):
        args = engine_args({"models": [{"model": "m.basalt", "backend-allow-unpaired": False}]})
        self.assertNotIn("--backend-allow-unpaired", args)


class EveryForwardedFlagReachesTheEngine(unittest.TestCase):
    """Nothing in the server reads `forward = true` of data/flags.toml: each such flag needs its own step that puts it on the engine's command line, and one added
    without it would be lost the way --backend was. Every scope \"entry\" flag the table forwards, given on the command line, in the engine section and in a model's
    entry, is in the argument list the engine gets; a flag this test cannot give a value to fails it, so the next one is looked at."""

    SAMPLES = {"backend": "vulkan", "device": "2"}   # a value each flag accepts; a switch needs none

    def forwarded(self):
        from serve.config import SERVER_FLAGS
        from serve.flag_table import facts
        return {name: facts(e) for name, e in SERVER_FLAGS.items() if facts(e).get("forward") and facts(e).get("scope") == "entry"}

    def test_the_list_is_what_the_table_says(self):
        self.assertLessEqual({"backend", "device", "backend-allow-unpaired"}, set(self.forwarded()))

    def test_each_reaches_the_engine_from_each_place(self):
        flags = set(FLAGS)
        for name, fact in self.forwarded().items():
            switch = fact.get("action") == "switch"
            self.assertTrue(switch or name in self.SAMPLES, f"--{name}: give this test a value for it (SAMPLES), the flag is forwarded")
            flags.add("--" + name)
            value = True if switch else self.SAMPLES[name]
            cli = ["--" + name] + ([] if switch else [value])
            for where, doc, line in (("command line", {"models": [{"model": "m.basalt"}]}, cli),
                                     ("engine section", {"engine": {name: value}, "models": [{"model": "m.basalt"}]}, []),
                                     ("model entry", {"models": [{"model": "m.basalt", name: value}]}, [])):
                with mock.patch("serve.tests.test_backend_forward.FLAGS", tuple(flags)):
                    args = engine_args(doc, line)
                self.assertIn("--" + name, args, f"--{name} from the {where} did not reach the engine: {args}")
                if not switch:
                    self.assertEqual(last(args, "--" + name), value, f"--{name} from the {where}: {args}")


class BenchStartsTheEngineOnTheSameBackend(unittest.TestCase):
    """basalt-bench starts the engine with the words `bench_args` prints for its config: the same backend flags, from the same places."""

    def test_bench_args(self):
        from serve.config import bench_args
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            path.write_text(json.dumps({"engine": {"backend": "vulkan", "device": "1"}, "models": [{"model": "m.basalt", "backend-allow-unpaired": True}]}))
            with mock.patch("serve.config.engine_flags_of", return_value=set(FLAGS)):
                out = bench_args(str(path), "basalt")
        self.assertEqual((last(out, "--backend"), last(out, "--device")), ("vulkan", "1"), out)
        self.assertIn("--backend-allow-unpaired", out)


if __name__ == "__main__":
    unittest.main()
