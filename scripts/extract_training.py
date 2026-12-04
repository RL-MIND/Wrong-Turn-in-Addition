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
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--model", choices=("qwen35_4b", "qwen38_27b"), required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    devices = args.gpus.split(",")
    if not devices or any(not d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        parser.error("Expected distinct physical GPU numbers")
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpus, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "failed",
        "model": args.model,
        "scope": "Two-question exporter smoke check; not full training extraction",
    }
    try:
        tests = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
            env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
            capture_output=True,
            text=True,
        )
        (args.output / "tests.log").write_text(tests.stdout + tests.stderr, encoding="utf-8")
        if tests.returncode:
            raise ValueError("CPU checks failed")
        from wrong_turn.catalog import resolve, root
        from wrong_turn.data_index import digest
        from wrong_turn.protocol import MODELS
        from wrong_turn.datasets import normalize_questions
        from wrong_turn.baselines.engine import Engine
        from wrong_turn.feature_export import write_features

        prepared = args.prepared.resolve(strict=True)
        provenance = json.loads((prepared / "provenance.json").read_text())
        if (
            provenance["status"] != "question_splits_prepared"
            or digest(prepared / "splits.json") != provenance["output_sha256"]
        ):
            raise ValueError("Prepared questions do not match their provenance")
        if str(resolve(args.model, "test")) != provenance["inputs"]["registered_test"]["path"]:
            raise ValueError("Prepared data and requested model have different frozen tests")
        split = json.loads((prepared / "splits.json").read_text())
        if len(split["train"]) != 4000 or len(split["validation"]) != 1000:
            raise ValueError("Expected prepared 4000/1000 questions")
        rows = [split["train"][0], split["validation"][0]]
        spec = MODELS[args.model]
        normalize_questions(rows, spec.width, spec.answer_length, 2)
        engine = Engine(resolve(args.model, "model"))
        report["precision"] = engine.precision_receipt
        destination = root() / "feature_checks" / args.output.name / args.model
        report["destination"] = str(destination)
        report["prepared_sha256"] = provenance["output_sha256"]
        report["capture"] = write_features(destination, rows, engine, spec.answer_length)
        if report["capture"]["status"] != "features_captured":
            raise ValueError("At least one trajectory is unsupported; inspect capture failures")
        import h5py

        with h5py.File(destination / "natural.h5", "r") as handle:
            report["position_shapes"] = {
                name: list(group["flows"].shape)
                for name, group in handle["all_token_results"].items()
            }
        report["status"] = "exporter_smoke_passed"
    except Exception:
        report["error"] = traceback.format_exc()
    report["source_sha256"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    package = args.output / "release_feature_check.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for name in ("report.json", "tests.log"):
            if (args.output / name).is_file():
                archive.add(args.output / name, arcname=name)
    print(json.dumps({"status": report["status"], "package": str(package)}, indent=2), flush=True)
    if report["status"] != "exporter_smoke_passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
