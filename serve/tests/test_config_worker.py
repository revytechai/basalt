"""A config file that names worker-allow-network as a setting is refused."""
from __future__ import annotations

import unittest

from serve.config import build_parser, load_config_file
from serve.tests.test_config import conf, parse


class Network(unittest.TestCase):
    def test_a_config_file_that_names_it_is_refused(self):
        flag, hint = "--worker-allow-network", "worker-allow-network can't be set in a config file; pass --worker-allow-network on the command line"
        self.assertEqual(parse([flag])[3], [flag])
        for key in ("worker-allow-network", "--worker_allow_network", "Worker-Allow-Network"):
            for value in (True, False, "1"):
                for obj in ({"engine": {key: value}, "models": [{"model": "m"}]}, {"models": [{"model": "m", key: value}]}):
                    with self.subTest(key=key, value=value, obj=obj):
                        path, parser = conf(obj), build_parser()
                        with self.assertRaisesRegex(ValueError, hint):
                            load_config_file(path, parser)


if __name__ == "__main__":
    unittest.main()
