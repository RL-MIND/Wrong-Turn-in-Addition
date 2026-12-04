import json
from pathlib import Path
import struct
import tempfile
import unittest
from wrong_turn.baselines.precision import checkpoint_precision, weight_metadata


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def checkpoint(self, config, dtypes):
        (self.root / "config.json").write_text(json.dumps(config))
        header, data = {}, b""
        sizes = {"BF16": 2, "F16": 2, "F32": 4}
        for index, dtype in enumerate(dtypes):
            start = len(data)
            data += bytes(sizes[dtype])
            header[f"layer_{index}.weight"] = dict(
                dtype=dtype, shape=[1], data_offsets=[start, len(data)]
            )
        raw = json.dumps(header).encode()
        (self.root / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)

    def test_parent_dtype_is_used_when_text_config_omits_it(self):
        self.checkpoint(
            {"torch_dtype": "bfloat16", "text_config": {"num_hidden_layers": 34}}, ["BF16"]
        )
        dtype, receipt = checkpoint_precision(self.root)
        self.assertEqual(dtype, "bfloat16")
        self.assertEqual(receipt["selected_from"], "root")

    def test_explicit_text_dtype_takes_precedence(self):
        self.checkpoint({"dtype": "bfloat16", "text_config": {"dtype": "float16"}}, ["F16"])
        dtype, receipt = checkpoint_precision(self.root)
        self.assertEqual(dtype, "float16")
        self.assertEqual(receipt["selected_from"], "text_config")

    def test_missing_declaration_uses_uniform_stored_dtype(self):
        self.checkpoint({"text_config": {"num_hidden_layers": 34}}, ["BF16", "BF16"])
        dtype, receipt = checkpoint_precision(self.root)
        self.assertEqual(dtype, "bfloat16")
        self.assertEqual(receipt["selected_from"], "uniform_safetensors_headers")

    def test_missing_declaration_does_not_guess_mixed_precision(self):
        self.checkpoint({}, ["BF16", "F32"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            checkpoint_precision(self.root)

    def test_declared_float32_is_not_silently_replaced(self):
        self.checkpoint({"dtype": "float32"}, ["F32"])
        with self.assertRaisesRegex(ValueError, "requires declared"):
            checkpoint_precision(self.root)

    def test_conflicting_alias_fields_are_rejected(self):
        self.checkpoint({"dtype": "float16", "torch_dtype": "bfloat16"}, ["BF16"])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            checkpoint_precision(self.root)

    def test_header_read_is_bounded_by_actual_file(self):
        (self.root / "model.safetensors").write_bytes(struct.pack("<Q", 2**63))
        with self.assertRaisesRegex(ValueError, "header length"):
            weight_metadata(self.root)


if __name__ == "__main__":
    unittest.main()
