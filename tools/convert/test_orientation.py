"""Every checkpoint tensor the converter reads is taken in the orientation its model's transformers loader declares
(Track 2823: Ergo's shared-expert matrices are stored [in, out], and being square in the real model, no shape check
caught the converter copying them as [out, in]).  Runs under pytest and unittest alike."""

import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import orientation as O  # noqa: E402

# Each architecture's entry of transformers' conversion_mapping.py, as fetched from upstream (see the file's header).
MAPPINGS = {"ergo": pathlib.Path(__file__).resolve().parent / "testdata" / "transformers_conversion_mapping_ergo.txt"}
CONVERTER = re.compile(r'WeightConverter\(\s*source_patterns=r"([^"]+)",\s*target_patterns="[^"]*",\s*'
                       r'operations=\[([^\]]*)\],?\s*\)')


def transposed_in(mapping_text):
    """The native tensor names whose WeightConverter carries a Transpose.  Strict: every WeightConverter( must parse
    as one raw source pattern, one target and its operations, or this raises rather than skip one."""
    found = CONVERTER.findall(mapping_text)
    if len(found) != mapping_text.count("WeightConverter("):
        raise ValueError("a WeightConverter entry this reader cannot parse; extend the reader")
    return {src.replace("\\.", ".") for src, ops in found if "Transpose(" in ops}


class TestOrientation(unittest.TestCase):
    def test_declared_tables_match_the_transformers_snapshot(self):
        self.assertEqual(set(O.STORED_IN_OUT), set(MAPPINGS))
        for arch, path in MAPPINGS.items():
            self.assertEqual(set(O.STORED_IN_OUT[arch]), transposed_in(path.read_text()), arch)

    def test_the_reader_sees_a_transpose_and_refuses_what_it_cannot_parse(self):
        one = ('WeightConverter(\n source_patterns=r"feed_forward\\.up",\n target_patterns="mlp.up",\n'
               ' operations=[Transpose(dim0=0, dim1=1)],\n)')
        self.assertEqual(transposed_in(one), {"feed_forward.up"})
        listed = 'WeightConverter(source_patterns=[r"a", r"b"], operations=[Transpose(dim0=0, dim1=1)])'
        with self.assertRaisesRegex(ValueError, "cannot parse"):
            transposed_in(listed)

    def test_stored_shape_is_the_model_shape_reversed_for_in_out(self):
        self.assertEqual(O.stored_shape("ergo", "feed_forward.shared_up_proj", (96, 64)), (64, 96))
        self.assertEqual(O.stored_shape("ergo", "attention.wqkv.weight", (80, 64)), (80, 64))
        self.assertTrue(O.is_in_out("ergo", "feed_forward.gate_kernel"))
        self.assertFalse(O.is_in_out("ergo", "attention.wo.weight"))

    def test_a_listed_tensor_must_be_2d(self):
        with self.assertRaisesRegex(ValueError, "2-D"):
            O.stored_shape("ergo", "feed_forward.gate_kernel", (4, 8, 2))


if __name__ == "__main__":
    unittest.main()
