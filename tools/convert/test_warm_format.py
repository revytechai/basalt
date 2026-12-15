import argparse
import os
import re

import pytest

import warm_format as wf

HEADER = os.path.join(os.path.dirname(__file__), "..", "..", "src", "moe", "warm_format.hpp")


def header_text():
    with open(HEADER) as f:
        return f.read()


def test_names_and_key_match_the_cpp_header():
    text = header_text()
    body = text[text.index("inline const char* warm_format_name("):]
    body = body[:body.index("\n}\n")]
    names = set(re.findall(r'return "([a-z0-9.\-]+)";', body))
    assert names == set(wf.WARM_FORMAT_BYTES_PER_32)
    assert 'kWarmFormatKey = "%s"' % wf.WARM_FORMAT_KEY in text
    assert "kDefaultWarmFormat = WarmFormat::Q2aG32Fp8;" in text
    assert wf.DEFAULT_WARM_FORMAT == "q2a-g32-fp8"


def test_bytes_per_32_match_the_cpp_table():
    table = dict((n, int(b)) for n, b in re.findall(r'\{"([a-z0-9.\-]+)", (\d+)\}', header_text()))
    assert table == wf.WARM_FORMAT_BYTES_PER_32


def test_flag_default_and_choice():
    p = wf.add_warm_format_argument(argparse.ArgumentParser())
    assert p.parse_args([]).warm_format == "q2a-g32-fp8"
    assert p.parse_args(["--warm-format", "q3a-g32-fp8"]).warm_format == "q3a-g32-fp8"
    assert p.parse_args(["--warm-format", "none"]).warm_format == "none"


@pytest.mark.parametrize("bad", ["q2", "Q2A-G32-FP8", "", "q2a"])
def test_refusals(bad):
    with pytest.raises(ValueError):
        wf.parse_warm_format(bad)
    p = wf.add_warm_format_argument(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        p.parse_args(["--warm-format", bad])


def test_metadata():
    assert wf.warm_format_metadata("q2a-g32-fp8-o0.5") == {"moe.warm_format": "q2a-g32-fp8-o0.5"}


def test_flag_refusal_explains_q2(capsys):
    p = wf.add_warm_format_argument(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        p.parse_args(["--warm-format", "q2"])
    assert "q2a-g32-fp8" in capsys.readouterr().err
