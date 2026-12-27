"""A release archive and the container image hold every model, the deprecated ones too: the BASALT_MODELS each is built with, run through
cmake/models.cmake itself. `all` alone leaves the deprecated ones out."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def listed(name):
    return re.search(rf"^set\({name} ([^)]*)\)", (ROOT / "cmake/models.cmake").read_text(encoding="utf-8"), re.M)[1].split()


def value_in(path, pattern):
    found = re.findall(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M)
    assert len(found) == 1, f"{path}: {found}"
    return found[0]


def registered(models, tmp_path):
    """The models a configure with that value registers."""
    if shutil.which("cmake") is None:
        pytest.skip("no cmake")
    probe = tmp_path / "probe.cmake"
    probe.write_text(f'cmake_minimum_required(VERSION 3.24)\ninclude("{ROOT.as_posix()}/cmake/models.cmake")\n', encoding="utf-8")
    subprocess.run(["cmake", f"-DBASALT_MODELS={models}", "-P", probe.name], cwd=tmp_path, check=True, capture_output=True, text=True)
    text = (tmp_path / "generated/builtin_models.inc").read_text(encoding="utf-8")
    return re.findall(r"BASALT_BUILT_MODEL\((\w+)\)", text)


@pytest.mark.parametrize("path, pattern", [(".github/workflows/release.yml", r'"?-DBASALT_MODELS=([^"\s]+)"?$'),
                                           ("Dockerfile", r'^ARG BASALT_MODELS="?([^"\n]+)"?$')])
def test_what_ships_holds_every_model(path, pattern, tmp_path):
    have = registered(value_in(path, pattern), tmp_path)
    assert sorted(have) == sorted(listed("BASALT_BUILTIN_MODELS"))


def test_all_alone_and_in_a_list(tmp_path):
    known, deprecated = listed("BASALT_BUILTIN_MODELS"), listed("BASALT_DEPRECATED_MODELS")
    default = [m for m in known if m not in deprecated]
    assert deprecated
    assert registered("all", tmp_path) == default
    assert registered(f"all;{deprecated[0]};{default[0]}", tmp_path) == [*default, deprecated[0]]
    assert registered(default[0], tmp_path) == default[:1]
