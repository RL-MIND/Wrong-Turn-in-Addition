import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import h5py
import torch
from wrong_turn.feature_export import trajectory, write_features


def engine_fixture(tokens):
    layer = torch.nn.Identity()
    calls = []

    def forward(sequences, capture):
        calls.append(list(sequences[0]))
        value = torch.tensor([[[float(len(sequences[0])), 2.0]]])
        hidden = layer(value)
        logits = torch.zeros(1, 12)
        logits[0, tokens[min(len(calls) - 1, len(tokens) - 1)]] = 10
        return logits, {1: hidden[:, -1]}

    return (
        SimpleNamespace(
            prompt=lambda q: [11],
            layers=[layer],
            forward=forward,
            inverse={i: i for i in range(10)},
        ),
        calls,
    )


class FeatureExportTests(unittest.TestCase):
    def test_final_digit_is_read_back_and_prefix_contains_only_generated_tokens(self):
        engine, calls = engine_fixture([4, 7, 8])
        result = trajectory(engine, "unused", 2)
        self.assertEqual(calls, [[11], [11, 4], [11, 4, 7]])
        self.assertEqual(result["digits"], ["4", "7"])
        self.assertEqual(len(result["states"]), 3)
        self.assertEqual(result["states"][2].shape, (2, 2))
        self.assertEqual(len(engine.layers[0]._forward_pre_hooks), 0)

    def test_non_digit_is_not_replaced_by_a_restricted_greedy_choice(self):
        engine, calls = engine_fixture([10])
        result = trajectory(engine, "unused", 2)
        self.assertEqual(result["status"], "unsupported_trajectory")
        self.assertEqual(result["token_id"], 10)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(engine.layers[0]._forward_pre_hooks), 0)

    def test_hdf5_rows_and_extra_state_are_aligned_without_completion_marker(self):
        engine, _ = engine_fixture([4, 7, 8])
        rows = [
            {
                "sample_idx": 21,
                "source_data_idx": 32,
                "source_id": "fixture",
                "question": "unused",
                "truth": "47",
            }
        ]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory) / "export"
            result = write_features(root, rows, engine, 2)
            self.assertEqual(result["status"], "features_captured")
            with h5py.File(root / "natural.h5", "r") as handle:
                self.assertEqual(handle["samples/source_data_idx"][:].tolist(), [32])
                self.assertEqual(
                    handle["all_token_results/pos_1/inputs"].asstr()[:].tolist(), ["7"]
                )
                self.assertEqual(handle["all_token_results/extra/flows"].shape, (1, 2, 2))
            self.assertFalse((root / "COMPLETE.json").exists())

    def test_failed_trajectory_does_not_publish_a_complete_hdf5(self):
        engine, _ = engine_fixture([10])
        rows = [
            {
                "sample_idx": 0,
                "source_data_idx": 0,
                "source_id": "fixture",
                "question": "unused",
                "truth": "47",
            }
        ]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory) / "export"
            result = write_features(root, rows, engine, 2)
            self.assertEqual(result["status"], "incomplete")
            self.assertFalse((root / "natural.h5").exists())
            self.assertTrue((root / "natural.partial.h5").exists())


if __name__ == "__main__":
    unittest.main()
