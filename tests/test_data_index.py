import contextlib
import io
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from wrong_turn.data_index import create_database, inspect_file, overlap_report, index_model


SPEC = SimpleNamespace(width=2, answer_length=3)


class DataIndexTests(unittest.TestCase):
    def test_cpu_entrypoint_packages_metadata_without_raw_questions_or_index(self):
        from wrong_turn.catalog import register_many

        script = Path(__file__).resolve().parents[1] / "scripts/index_data.py"
        spec = importlib.util.spec_from_file_location("data_index_runner", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tests = root / "test.json"
            pool = root / "pool.json"
            rows = [
                {
                    "question": f"{4000000000+i} + 5000000000 + 6000000000",
                    "truth": str(15000000000 + i),
                }
                for i in range(1000)
            ]
            tests.write_text(json.dumps(rows))
            pool.write_text(json.dumps(rows[:2]))
            output = root / "report"
            with patch.dict(os.environ, {"WRONG_TURN_DATA": str(root / "data")}), patch.object(
                sys,
                "argv",
                [
                    str(script),
                    "--legacy-root",
                    str(root),
                    "--models",
                    "qwen3_4b",
                    "--output",
                    str(output),
                ],
            ), patch.object(
                module.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "fixture", ""),
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                register_many(
                    [
                        dict(model="qwen3_4b", role="test", path=tests),
                        dict(model="qwen3_4b", role="pool", path=pool),
                    ]
                )
                module.main()
            report = json.loads((output / "report.json").read_text())
            self.assertFalse(report["gpu_used"])
            self.assertEqual(report["models"]["qwen3_4b"]["source_count"], 1000)
            self.assertEqual(report["models"]["qwen3_4b"]["split_collisions"], [])
            with tarfile.open(output / "release_data_index.tar.gz") as archive:
                self.assertEqual(set(archive.getnames()), {"report.json", "tests.log"})
                text = archive.extractfile("report.json").read().decode()
                self.assertNotIn(rows[0]["question"], text)

    def test_permutations_and_counterfactual_chain_cannot_hide_split_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "splits.json"
            path.write_text(
                json.dumps(
                    {
                        "train": [{"question": "41 + 42 + 43"}],
                        "validation": [{"question": "43 + 41 + 42"}],
                        "test": [{"question": "51 + 52 + 53"}],
                    }
                )
            )
            pairs = Path(directory) / "pairs.json"
            pairs.write_text(
                json.dumps(
                    [
                        {"original_question": "41 + 42 + 43", "flip_question": "45 + 46 + 47"},
                        {"original_question": "45 + 46 + 47", "flip_question": "51 + 52 + 53"},
                    ]
                )
            )
            connection = create_database(":memory:")
            for p in (path, pairs):
                self.assertEqual(
                    inspect_file(connection, p, "historical", SPEC)["status"], "indexed"
                )
            report = overlap_report(connection)
            self.assertEqual(report["source_count"], 3)
            self.assertEqual(report["family_count"], 1)
            self.assertEqual(
                report["split_collisions"][0]["splits"], ["test", "train", "validation"]
            )
            connection.close()

    def test_bad_record_rolls_back_whole_file_without_removing_prior_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            valid = Path(directory) / "valid.json"
            invalid = Path(directory) / "invalid.json"
            valid.write_text(json.dumps([{"question": "41 + 42 + 43"}]))
            invalid.write_text(
                json.dumps(
                    [{"question": "51 + 52 + 53"}, {"question": "61 + 62 + 63", "truth": "000"}]
                )
            )
            connection = create_database(":memory:")
            inspect_file(connection, valid, "historical", SPEC)
            result = inspect_file(connection, invalid, "historical", SPEC)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 1)
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0], 1
            )
            connection.close()

    def test_duplicate_files_are_reported_without_deleting_or_duplicating_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history = root / "old"
            history.mkdir()
            content = json.dumps([{"question": "41 + 42 + 43", "generation": "126"}])
            for name in ("one.json", "two.json"):
                (history / name).write_text(content)
            with contextlib.redirect_stdout(io.StringIO()):
                report = index_model(root / "index", SPEC, {}, [history])
            self.assertEqual(report["source_count"], 1)
            self.assertEqual(len(report["duplicate_files"]), 1)
            self.assertFalse(report["release_data_validated"])
            self.assertEqual((history / "one.json").read_text(), content)
            with contextlib.closing(sqlite3.connect(root / "index/sources.sqlite3")) as connection:
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0], 2
                )
            with self.assertRaises(FileExistsError):
                index_model(root / "index", SPEC, {}, [history])

    def test_hdf5_is_metadata_only_and_unknown_records_are_not_certified(self):
        import h5py

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5 = root / "natural.h5"
            with h5py.File(h5, "w") as handle:
                handle.create_dataset(
                    "all_token_results/pos_0/flows", shape=(2, 3, 4), dtype="float32"
                )
            unknown = root / "other.json"
            unknown.write_text('{"unrecognized_question_column": "41 + 42 + 43"}')
            connection = create_database(":memory:")
            result = inspect_file(connection, h5, "historical", SPEC)
            self.assertEqual(result["status"], "activation_metadata_only")
            self.assertEqual(result["datasets"][0]["shape"], [2, 3, 4])
            self.assertNotIn("sha256", result)
            self.assertEqual(
                inspect_file(connection, unknown, "historical", SPEC)["status"],
                "no_recognized_questions",
            )
            connection.close()


if __name__ == "__main__":
    unittest.main()
