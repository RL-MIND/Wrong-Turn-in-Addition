import unittest
from wrong_turn.data import arithmetic, validate_pair, verify_source_splits
from wrong_turn.protocol import entropy_only, head_correction, recurrent_correction


class PaperContracts(unittest.TestCase):

    def test_unresolved_head_uses_three_candidates(self):
        ent = {5: [3, 3], 4: [1, 1], 6: [2, 2]}
        scores = {5: 10, 4: 0, 6: 0}
        self.assertEqual(head_correction(5, scores, scores, ent), (4, "unresolved"))

    def test_low_route_excludes_other_neighbor(self):
        ent = {5: [3, 3], 4: [0, 0], 6: [2, 2]}
        self.assertEqual(
            head_correction(5, {5: 9, 4: 0, 6: 0}, {5: 0, 4: 8, 6: 0}, ent), (6, "low")
        )

    def test_head_and_entropy_ties_differ(self):
        ent = {0: [1], 9: [1], 8: [1]}
        scores = {0: 0, 9: 2, 8: 0}
        self.assertEqual(head_correction(9, scores, scores, ent)[0], 0)
        self.assertEqual(entropy_only(9, ent), 9)

    def test_disagreement_retains_proposal(self):
        self.assertEqual(entropy_only(5, {5: [3, 3], 4: [1, 2], 6: [2, 1]}), 5)

    def test_recurrent_energy_tie_and_strict_entropy(self):
        energies = {0: 10, 9: 1, 1: 1}
        self.assertEqual(recurrent_correction(0, energies, {0: [2], 9: [1], 1: [0]}), 9)
        self.assertEqual(recurrent_correction(0, energies, {0: [1], 9: [1], 1: [0]}), 0)

    def test_invalid_entropy_rejected(self):
        with self.assertRaises(ValueError):
            entropy_only(0, {0: [], 9: [], 1: []})
        with self.assertRaises(ValueError):
            entropy_only(0, {0: [float("nan")], 9: [0], 1: [1]})

    def test_paper_counterfactual_and_prefix_correctness(self):
        original = (9713138890, 5336394197, 9510206902)
        flipped = (9713138890, 5339394197, 9517206902)
        answer = str(sum(original))
        alternative = str(sum(flipped))
        self.assertEqual(answer, "24559739989")
        self.assertEqual(alternative, "24569739989")
        result = validate_pair(
            original, flipped, 3, alternative[:4] + "bad", alternative[:4] + "bad", "first_error"
        )
        self.assertEqual((result["carry_from"], result["carry_to"]), (0, 1))
        validate_pair(original, flipped, 3, answer[:4] + "bad", alternative[:4] + "bad", "correct")
        with self.assertRaises(ValueError):
            validate_pair(original, flipped, 3, "0" + alternative[1:], alternative, "first_error")
        changed_suffix = (flipped[0] + 1, flipped[1], flipped[2])
        with self.assertRaises(ValueError):
            validate_pair(
                original, changed_suffix, 3, alternative, str(sum(changed_suffix)), "first_error"
            )
        with self.assertRaises(ValueError):
            verify_source_splits(
                {"train": [(original, flipped)], "test": [(tuple(reversed(flipped)), original)]}
            )


if __name__ == "__main__":
    unittest.main()
