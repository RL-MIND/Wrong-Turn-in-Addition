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
    from wrong_turn.protocol import MODELS
    from wrong_turn.training_data import prepare

    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", required=True, type=Path)
    parser.add_argument("--index-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "models": {}, "gpu_used": False}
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
        for model, folder in (("qwen35_4b", "35"), ("qwen38_27b", "27b")):
            try:
                source = args.legacy_root / "data/supervised_cross_model_v2" / folder
                report["models"][model] = prepare(
                    source,
                    resolve(model, "test"),
                    args.index_root / model / "sources.sqlite3",
                    root() / "prepared" / args.output.name / model,
                    MODELS[model],
                )
            except Exception:
                report["models"][model] = {"status": "failed", "error": traceback.format_exc()}
        report["status"] = (
            "question_splits_prepared"
            if all(x["status"] == "question_splits_prepared" for x in report["models"].values())
            else "open_items"
        )
    except Exception:
        report["error"] = traceback.format_exc()
    report["source_sha256"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    package = args.output / "release_training_data.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for name in ("report.json", "tests.log"):
            if (args.output / name).is_file():
                archive.add(args.output / name, arcname=name)
    print(json.dumps({"status": report["status"], "package": str(package)}, indent=2), flush=True)
    if report["status"] != "question_splits_prepared":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
