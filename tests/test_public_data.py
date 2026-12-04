import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from wrong_turn.catalog import resolve
from wrong_turn.public_data import install_verified, relocate_catalog


class PublicDataTests(unittest.TestCase):
    def test_copy_is_verified_repeatable_and_does_not_overwrite_other_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.pkl"
            target = root / "data/raw/pool.pkl"
            source.write_bytes(b"verified fixture")
            expected = hashlib.sha256(source.read_bytes()).hexdigest()
            install_verified(source, target, expected)
            install_verified(source, target, expected)
            self.assertEqual(source.read_bytes(), target.read_bytes())
            target.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                install_verified(source, target, expected)
            self.assertEqual(target.read_bytes(), b"different")

    def test_catalog_relocation_preserves_other_inputs_and_rejects_another_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "pool.pkl"
            target.write_bytes(b"fixture")
            expected = hashlib.sha256(target.read_bytes()).hexdigest()
            path = root / "catalog.local.json"
            other = {"path": "/models/unchanged", "kind": "directory"}
            data = {
                "version": 1,
                "entries": {
                    "qwen3_4b/pool": {"path": "/old/pool.pkl", "sha256": expected},
                    "qwen3_4b/model": other,
                },
            }
            path.write_text(json.dumps(data))
            with patch.dict(os.environ, {"WRONG_TURN_DATA": str(root)}), patch(
                "wrong_turn.public_data.POOL_SHA256", expected
            ):
                relocate_catalog(target)
                relocate_catalog(target)
                saved = json.loads(path.read_text())
                self.assertEqual(saved["entries"]["qwen3_4b/model"], other)
                self.assertEqual(resolve("qwen3_4b", "pool"), target.resolve())
                saved["entries"]["qwen3_4b/pool"]["sha256"] = "another pool"
                path.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "different or unverified"):
                    relocate_catalog(target)
                self.assertFalse((root / ".catalog.lock").exists())

    def test_fresh_checkout_pool_resolution_does_not_require_old_catalog(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"WRONG_TURN_DATA": directory}
        ), patch(
            "wrong_turn.public_data.bundled_pool", return_value=Path(directory) / "public.pkl"
        ):
            self.assertEqual(resolve("qwen3_4b", "pool"), Path(directory) / "public.pkl")
            with self.assertRaisesRegex(ValueError, "Register"):
                resolve("qwen35_4b", "pool")


if __name__ == "__main__":
    unittest.main()
