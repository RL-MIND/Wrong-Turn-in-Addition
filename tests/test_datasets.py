import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from wrong_turn.catalog import load, register, register_many, resolve
from wrong_turn.datasets import normalize_questions, read_questions, select_equivalent_tests


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        env = patch.dict(os.environ, WRONG_TURN_DATA=str(self.root / "catalog"))
        env.start()
        self.addCleanup(env.stop)

    def write(self, name, rows):
        path = self.root / name
        path.write_text(json.dumps(rows), encoding="utf-8")
        return path

    def test_json_and_original_pickle_have_same_source_identity(self):
        values = [[71, 83, 92], [72, 84, 93]]
        a = self.root / "original.pkl"
        a.write_bytes(pickle.dumps(values))
        b = self.write(
            "frozen.json",
            [
                {"question": "71 + 83 + 92", "truth": "246"},
                {"question": "72 + 84 + 93", "truth": "249"},
            ],
        )
        self.assertEqual(read_questions(a, 2, 3, 2), read_questions(b, 2, 3, 2))
        selected, aliases, errors = select_equivalent_tests([a, b], 2, 3, 2)
        self.assertEqual(len(aliases), 2)
        self.assertFalse(errors)
        self.assertIsNotNone(selected)

    def test_duplicate_permutation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Permutation-equivalent"):
            normalize_questions([[71, 83, 92], [92, 71, 83]], 2, 3)

    def test_wrong_truth_and_negative_operand_are_rejected(self):
        for record in (
            {"question": "71 + 83 + 92", "truth": "245"},
            {"question": "-71 + 83 + 92", "truth": "104"},
        ):
            with self.assertRaises(ValueError):
                normalize_questions([record], 2, 3)

    def test_conflicting_frozen_sets_are_not_selected(self):
        a = self.write("a.json", [[71, 83, 92]])
        b = self.write("b.json", [[72, 83, 92]])
        with self.assertRaisesRegex(ValueError, "Multiple distinct"):
            select_equivalent_tests([a, b], 2, 3, 1)

    def test_registration_is_atomic_on_conflicting_entry(self):
        a = self.write("a.json", [[71, 83, 92]])
        b = self.write("b.json", [[72, 83, 92]])
        register("qwen3_4b", "test", a)
        with self.assertRaises(ValueError):
            register_many(
                [
                    dict(model="qwen3_4b", role="pool", path=b),
                    dict(model="qwen3_4b", role="test", path=b),
                ]
            )
        self.assertNotIn("qwen3_4b/pool", load()["entries"])
        self.assertEqual(resolve("qwen3_4b", "test"), a)

    def test_checksum_can_be_added_without_replacing_canonical_path(self):
        a = self.write("a.json", [[71, 83, 92]])
        register("qwen3_4b", "test", a)
        register("qwen3_4b", "test", a, checksum=True)
        self.assertIn("sha256", load()["entries"]["qwen3_4b/test"])
        register("qwen3_4b", "test", a)
        self.assertIn("sha256", load()["entries"]["qwen3_4b/test"])

    def test_changed_registered_file_is_detected(self):
        a = self.write("a.json", [[71, 83, 92]])
        register("qwen3_4b", "test", a)
        a.write_text("[]")
        with self.assertRaisesRegex(ValueError, "changed"):
            resolve("qwen3_4b", "test")

    def test_organization_runs_twice_without_copying_data(self):
        from wrong_turn.protocol import MODELS

        project = Path(__file__).resolve().parents[1]
        layout = json.loads((project / "configs/legacy_inputs.json").read_text())
        legacy, models, original = [self.root / x for x in ("legacy", "models", "original")]
        for folder in (legacy, models, original):
            folder.mkdir()
        layers = dict(qwen3_4b=36, qwen3_30b=48, qwen35_4b=32, qwen38_27b=64, gemma3_4b=34)
        for name, spec in MODELS.items():
            plan = layout[name]
            model = models / plan["model_directory"]
            model.mkdir()
            (model / "config.json").write_text(json.dumps({"num_hidden_layers": layers[name]}))
            scale = 10 ** (spec.width - 1)
            values = [[7 * scale, 8 * scale, 9 * scale + i] for i in range(1000)]
            if plan.get("original_test"):
                (original / plan["original_test"]).write_bytes(pickle.dumps(values))
                (original / plan["original_pool"]).write_bytes(pickle.dumps(values))
            else:
                path = legacy / plan["tests"][0]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(
                        [dict(question=" + ".join(map(str, v)), truth=str(sum(v))) for v in values]
                    )
                )
        for iteration in range(2):
            output = self.root / f"output_{iteration}"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(project / "scripts/organize_data.py"),
                    "--legacy-root",
                    str(legacy),
                    "--models-root",
                    str(models),
                    "--original-data-root",
                    str(original),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["status"], "registered")
            self.assertEqual(report["raw_files_copied"], 0)
            self.assertEqual(report["registered_entries"], 11)
        self.assertEqual(
            set(p.name for p in (self.root / "catalog").iterdir()),
            {"catalog.local.json", "historical.local.json"},
        )


if __name__ == "__main__":
    unittest.main()
