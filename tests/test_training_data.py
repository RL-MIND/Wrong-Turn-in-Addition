import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from wrong_turn.data_index import create_database, inspect_file
from wrong_turn.datasets import normalize_questions
from wrong_turn.training_data import validate_split, historical_overlap, prepare


SPEC = SimpleNamespace(width=10, answer_length=11)


def rows(count, offset=0):
    return [
        {
            "dataset_index": i,
            "question": f"{4000000000+i+offset} + 5000000000 + 6000000000",
            "truth": str(15000000000 + i + offset),
        }
        for i in range(count)
    ]


class TrainingDataTests(unittest.TestCase):
    def test_integer_index_mapping_preserves_original_assignment(self):
        result = validate_split(rows(3), {"train": [2, 0], "validation": [1]}, [], SPEC, 2, 1)
        self.assertEqual([r["source_data_idx"] for r in result["train"]], [2, 0])
        self.assertEqual(result["validation"][0]["split"], "validation")
        for bad in (
            {"train": [0, 0], "validation": [1]},
            {"train": [0, 1], "validation": [3]},
            {"train": [False, 1], "validation": [2]},
        ):
            with self.assertRaises(ValueError):
                validate_split(rows(3), bad, [], SPEC, 2, 1)

    def test_test_permutation_and_bad_row_ids_are_rejected(self):
        test = normalize_questions(
            [{"question": "6000000000 + 5000000000 + 4000000000", "truth": "15000000000"}], 10, 11
        )
        with self.assertRaisesRegex(ValueError, "frozen test"):
            validate_split(rows(3), {"train": [0, 1], "validation": [2]}, test, SPEC, 2, 1)
        raw = rows(3)
        raw[1]["dataset_index"] = 8
        with self.assertRaisesRegex(ValueError, "dataset_index"):
            validate_split(raw, {"train": [0, 1], "validation": [2]}, [], SPEC, 2, 1)

    def test_counterfactual_family_and_changed_index_inputs_block_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "training"
            source.mkdir()
            pair = root / "pair.json"
            pair.write_text(
                json.dumps(
                    [
                        {
                            "original_question": rows(1)[0]["question"],
                            "flip_question": rows(1, 1)[0]["question"],
                        }
                    ]
                )
            )
            database = root / "sources.sqlite3"
            connection = create_database(database)
            inspect_file(connection, pair, "historical", SPEC)
            connection.commit()
            connection.close()
            prepared = validate_split(rows(3), {"train": [0, 2], "validation": [1]}, [], SPEC, 2, 1)
            result = historical_overlap(
                database, prepared["train"] + prepared["validation"], source
            )
            self.assertEqual(len(result["source_family_split_collisions"]), 1)
            self.assertGreater(result["recognized_historical_overlap_count"], 0)
            pair.write_text("[]")
            result = historical_overlap(database, prepared["train"], source)
            self.assertEqual(result["changed_index_inputs"], [str(pair.resolve())])

    def test_prepare_exports_questions_only_without_certifying_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "old"
            source.mkdir()
            (source / "training_questions.json").write_text(json.dumps(rows(5000)))
            (source / "split.json").write_text(
                json.dumps({"train": list(range(4000)), "validation": list(range(4000, 5000))})
            )
            test = source / "test_questions.json"
            test.write_text(json.dumps(rows(1000, 6000)))
            database = root / "sources.sqlite3"
            connection = create_database(database)
            connection.close()
            destination = root / "prepared"
            result = prepare(source, test, database, destination, SPEC)
            self.assertEqual(result["status"], "question_splits_prepared")
            self.assertFalse(result["release_training_ready"])
            self.assertFalse(result["features_reused"])
            self.assertEqual(
                {p.name for p in destination.iterdir()}, {"splits.json", "provenance.json"}
            )
            with self.assertRaises(FileExistsError):
                prepare(source, test, database, destination, SPEC)


if __name__ == "__main__":
    unittest.main()
