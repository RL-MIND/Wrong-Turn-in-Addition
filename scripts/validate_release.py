import argparse
import ast
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tokenize
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def smoke(model_path):
    from wrong_turn.validation import smoke as validate_model

    return validate_model(model_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "failed",
        "source_sha256": {},
        "versions": {},
        "gpu_smoke_requested": args.model_path is not None,
        "visible_gpu": args.gpu,
        "python": sys.version,
    }
    try:
        for path in ROOT.rglob("*.py"):
            if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
                continue
            text = path.read_text(encoding="utf-8")
            ast.parse(text)
            if any(
                t.type == tokenize.COMMENT
                for t in tokenize.generate_tokens(io.StringIO(text).readline)
            ):
                raise ValueError(f"Code comment found: {path}")
            report["source_sha256"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        for name in ("torch", "transformers", "accelerate", "numpy", "h5py", "matplotlib"):
            try:
                report["versions"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                report["versions"][name] = "missing"
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
        test = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        (args.output / "tests.log").write_text(test.stdout + test.stderr, encoding="utf-8")
        report["tests_returncode"] = test.returncode
        if test.returncode:
            raise ValueError("CPU tests failed; inspect tests.log")
        if args.model_path is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
            report["smoke"] = smoke(args.model_path)
        report["status"] = "passed" if args.model_path else "cpu_passed_gpu_pending"
    except Exception:
        report["error"] = traceback.format_exc()
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    package = args.output / "release_validation.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for name in ("report.json", "tests.log"):
            if (args.output / name).exists():
                archive.add(args.output / name, arcname=name)
    print(json.dumps({"status": report["status"], "package": str(package)}, indent=2))
    if report["status"] == "failed":
        print(report.get("error", ""))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
