"""The server's argparse parser, as data/flags.toml makes it."""
from __future__ import annotations

import unittest
import warnings

from serve.config import build_parser, option_type


class Parser(unittest.TestCase):
    def test_a_switch_has_no_type(self):
        """argparse's on-off action takes no `type` from Python 3.14 on, and warns of it before."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            args = build_parser().parse_args(["--no-grammar"])
        self.assertIs(args.grammar, False)
        self.assertIs(build_parser().parse_args([]).grammar, True)
        self.assertIsNone(option_type("any", {"action": "on-off", "type": "int"}))


if __name__ == "__main__":
    unittest.main()
