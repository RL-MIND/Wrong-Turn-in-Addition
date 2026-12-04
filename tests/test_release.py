import json
from pathlib import Path
import tempfile
import unittest
import copy
from types import SimpleNamespace
import numpy as np
import torch
from wrong_turn.baselines.evaluate import decode
from wrong_turn.geometry import escape_ratio
from wrong_turn.mechanism.sampling import same_column_flip, make_triplet
from wrong_turn.mechanism.mining import proposed_transition
from wrong_turn.mechanism.summary import expected_conditions
from wrong_turn.mechanism.provenance import load_config
from wrong_turn.recurrent import assert_cache_equal


class Tokenizer:
    def decode(self, ids):
        return "".join(str(x) if x < 10 else "<eos>" for x in ids)


class Engine:
    def __init__(self):
        self.ids = list(range(10))
        self.inverse = dict(enumerate(self.ids))
        self.tok = Tokenizer()
        self.eos = {10}
        self.calls = []

    def prompt(self, question):
        return [99]

    def forward(self, sequences, capture=()):
        self.calls.append([list(s) for s in sequences])
        logits = torch.zeros(len(sequences), 11)
        logits[:, 3] = 1
        return logits, {layer: torch.ones(len(sequences), 1) for layer in capture}

    def normalized(self, hidden):
        return hidden


class ReleaseTests(unittest.TestCase):
    def test_cache_audit_detects_mutated_branch_and_metadata(self):
        original = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    keys=torch.zeros(1, 1, 2, 3), values=torch.ones(1, 1, 2, 3), _seen_tokens=2
                )
            ]
        )
        branch = copy.deepcopy(original)
        assert_cache_equal(original, branch)
        branch.layers[0].keys[0, 0, 0, 0] = 1
        with self.assertRaises(RuntimeError):
            assert_cache_equal(original, branch)
        branch = copy.deepcopy(original)
        branch.layers[0]._seen_tokens = 3
        with self.assertRaises(RuntimeError):
            assert_cache_equal(original, branch)
        legacy = SimpleNamespace(
            key_cache=[torch.zeros(1, 1, 2, 3)],
            value_cache=[torch.ones(1, 1, 2, 3)],
            _seen_tokens=2,
        )
        assert_cache_equal(legacy, copy.deepcopy(legacy))
        branch = copy.deepcopy(legacy)
        branch.value_cache[0][0, 0, 0, 0] = 2
        with self.assertRaises(RuntimeError):
            assert_cache_equal(legacy, branch)

    def test_next_state_reads_greedy_once_and_commits_prediction(self):
        engine = Engine()
        probe = torch.nn.Linear(1, 10)
        with torch.no_grad():
            probe.weight.zero_()
            probe.bias.zero_()
            probe.bias[7] = 1
        result = decode(
            engine,
            "not passed to scorer",
            {"length": 2, "layers": 1},
            "next_state",
            {"next": (probe, 1)},
        )
        self.assertEqual(engine.calls, [[[99]], [[99, 3]], [[99, 7]], [[99, 7, 3]]])
        self.assertEqual(result["tokens"], ["7", "7"])

    def test_eos_counts_missing_positions(self):
        engine = Engine()

        def forward(sequences, capture=()):
            logits = torch.zeros(1, 11)
            logits[0, 10] = 1
            return logits, {}

        engine.forward = forward
        self.assertEqual(
            decode(engine, "", {"length": 3, "layers": 1}, "original")["tokens"], ["<eos>", "", ""]
        )

    def test_actual_miner_accepts_correct_prefix_with_later_error(self):
        q = "9713138890 + 5336394197 + 9510206902"
        answer = "24559739989"
        flip = same_column_flip(q, 3, 1)
        self.assertIsNotNone(flip)
        row = make_triplet(
            question=q,
            generation=answer[:4] + "wrong",
            position=3,
            cohort="correct",
            target_carry=1,
            flip=flip,
            flip_generation=flip["answer"][:4] + "wrong",
            origin="test",
            selection_index=0,
        )
        self.assertEqual(row["cohort"], "correct")
        self.assertEqual(proposed_transition(q, answer[:4] + "wrong", 3, "correct", 42), (0, 1))

    def test_prompt_boundary_has_its_own_edge_conditions(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/mechanism.json")
        conditions = expected_conditions("claim23", "first_error", 0, config)
        self.assertIn("A_from_B_edge_H24_H27_single_edge", conditions)
        self.assertEqual(config["primary_position"], 1)

    def test_paired_knn_uses_local_scale_and_excludes_pair(self):
        angles = np.array([0, 0.01, 0.02, 0.04, 0.1, 0.5, 1, 2])
        reference = np.column_stack([np.cos(angles), np.sin(angles)])
        np.testing.assert_allclose(escape_ratio(reference, reference, np.arange(8)), np.ones(8))
        queries = reference[[6, 6]]
        observed = escape_ratio(reference, queries, [0, 7])
        expected = []
        for q, i in zip(queries, [0, 7]):
            others = np.delete(reference, i, axis=0)
            expected.append(
                np.sort(1 - others @ q)[:5].mean() / np.sort(1 - others @ reference[i])[:5].mean()
            )
        np.testing.assert_allclose(observed, expected)
        self.assertNotAlmostEqual(observed[0], observed[1])


if __name__ == "__main__":
    unittest.main()
