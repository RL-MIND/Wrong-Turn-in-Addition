import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class AdapterRunnerTests(unittest.TestCase):
    def run_fixture(self, model_parallel, diagnose_cache=False):
        script = Path(__file__).resolve().parents[1] / "scripts/validate_adapters.py"
        spec = importlib.util.spec_from_file_location("adapter_runner", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "check"
            workers = []

            def run(command, **kwargs):
                if "--inventory" in command:
                    destination = Path(command[command.index("--output") + 1])
                    destination.write_text(json.dumps({"hardware": [], "models": {}}))
                if "--worker" in command:
                    name = command[command.index("--worker") + 1]
                    self.assertEqual("--diagnose-cache" in command, diagnose_cache)
                    workers.append((name, command[command.index("--gpus") + 1]))
                    destination = Path(command[command.index("--output") + 1])
                    destination.mkdir()
                    failed = name == "qwen35_4b"
                    (destination / "report.json").write_text(
                        json.dumps(
                            {
                                "status": (
                                    "failed"
                                    if failed
                                    else "diagnostic_complete" if diagnose_cache else "passed"
                                )
                            }
                        )
                    )
                    return subprocess.CompletedProcess(command, int(failed), stdout="", stderr="")
                return subprocess.CompletedProcess(command, 0, stdout="test fixture", stderr="")

            args = SimpleNamespace(
                output=output,
                gpus="0,1,2,3" if model_parallel else "0,2",
                models="qwen35_4b,gemma3_4b",
                model_parallel=model_parallel,
                diagnose_cache=diagnose_cache,
            )
            with patch.object(module.subprocess, "run", side_effect=run), patch.object(
                module.importlib.metadata, "version", return_value="test-fixture"
            ), contextlib.redirect_stdout(io.StringIO()):
                status = module.coordinator(args)
            self.assertEqual(status, 1)
            expected = (
                [("qwen35_4b", "0,1,2,3"), ("gemma3_4b", "0,1,2,3")]
                if model_parallel
                else [("qwen35_4b", "0"), ("gemma3_4b", "2")]
            )
            self.assertEqual(workers, expected)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(
                summary["models"]["gemma3_4b"]["status"],
                "diagnostic_complete" if diagnose_cache else "passed",
            )
            self.assertEqual(
                summary["mode"], "cache_diagnostics" if diagnose_cache else "smoke_validation"
            )
            with tarfile.open(output / "release_adapter_check.tar.gz") as archive:
                self.assertIn("qwen35_4b/report.json", archive.getnames())
                self.assertIn("gemma3_4b/report.json", archive.getnames())
                self.assertIn("summary.json", archive.getnames())
                self.assertFalse(
                    any(
                        name.endswith((".pkl", ".safetensors", ".h5"))
                        for name in archive.getnames()
                    )
                )

    def test_failed_worker_does_not_skip_second_worker_or_bundle(self):
        self.run_fixture(False)

    def test_model_parallel_workers_receive_the_full_authorized_gpu_list(self):
        self.run_fixture(True)

    def test_diagnostics_keep_partial_failures_and_use_distinct_status(self):
        self.run_fixture(True, True)


if __name__ == "__main__":
    unittest.main()
