import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from wrong_turn.catalog import resolve, root
    from wrong_turn.data_index import index_model
    from wrong_turn.protocol import MODELS

    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", required=True, type=Path)
    parser.add_argument("--models", default="qwen3_4b,qwen35_4b,qwen38_27b,gemma3_4b")
    parser.add_argument("--main-activations", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    selected = args.models.split(",")
    if len(set(selected)) != len(selected) or any(name not in MODELS for name in selected):
        parser.error("Expected distinct supported model names")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "failed",
        "models": {},
        "qwen3_30b_validation": "deferred_by_user",
        "raw_files_copied": 0,
        "raw_files_removed": 0,
        "gpu_used": False,
    }
    try:
        tests = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
            env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
            capture_output=True,
            text=True,
        )
        (args.output / "tests.log").write_text(tests.stdout + tests.stderr, encoding="utf-8")
        report["tests_returncode"] = tests.returncode
        if tests.returncode:
            raise ValueError("CPU regression tests failed")
        layout = json.loads((ROOT / "configs/legacy_inputs.json").read_text())
        destination = root() / "indexes" / args.output.resolve().name
        destination.mkdir(parents=True, exist_ok=False)
        report["index_root"] = str(destination)
        for name in selected:
            try:
                registered = {"test": resolve(name, "test")}
                if layout[name].get("original_pool"):
                    registered["pool"] = resolve(name, "pool")
                history = [args.legacy_root / p for p in layout[name]["historical"]]
                current_mechanism = root() / name / "mechanism"
                if current_mechanism.exists():
                    history.append(current_mechanism)
                if name == "qwen3_4b" and args.main_activations:
                    registered["activations"] = args.main_activations.resolve(strict=True)
                report["models"][name] = index_model(
                    destination / name, MODELS[name], registered, history
                )
            except Exception:
                report["models"][name] = {"status": "failed", "error": traceback.format_exc()}
        report["status"] = (
            "failed"
            if any(x["status"] == "failed" for x in report["models"].values())
            else "indexed_with_open_items"
        )
    except Exception:
        report["error"] = traceback.format_exc()
    report["source_sha256"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    package = args.output / "release_data_index.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for name in ("report.json", "tests.log"):
            path = args.output / name
            if path.is_file():
                archive.add(path, arcname=name)
    print(json.dumps({"status": report["status"], "package": str(package)}, indent=2), flush=True)
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
