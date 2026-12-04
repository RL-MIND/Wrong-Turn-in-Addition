import argparse
import ast
import hashlib
import importlib.metadata
import inspect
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
from wrong_turn.protocol import MODELS


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def runtime_sources():
    records = []
    seen = set()
    for module_name, module in list(sys.modules.items()):
        if (
            module is None
            or not module_name.startswith("transformers.models.")
            or ".modeling_" not in module_name
        ):
            continue
        for name, value in list(vars(module).items()):
            if not inspect.isfunction(value) or not any(
                x in name for x in ("recurrent_gated_delta_rule", "l2norm")
            ):
                continue
            if id(value) in seen:
                continue
            seen.add(id(value))
            try:
                source = inspect.getsource(value)
                records.append(
                    {
                        "module": module_name,
                        "name": name,
                        "signature": str(inspect.signature(value)),
                        "sha256": hashlib.sha256(source.encode()).hexdigest(),
                        "source": source[:20000],
                    }
                )
            except (OSError, TypeError, ValueError):
                records.append({"module": module_name, "name": name, "source_unavailable": True})
            if len(records) >= 6:
                return records
    return records


def inventory(args):
    import torch
    from wrong_turn.catalog import resolve

    devices = args.gpus.split(",")
    if torch.cuda.device_count() != len(devices):
        raise ValueError("Visible GPU count differs from the requested physical GPU list")
    hardware = []
    for index, physical in enumerate(devices):
        with torch.cuda.device(index):
            free, total = torch.cuda.mem_get_info()
        hardware.append(
            {
                "physical_id": physical,
                "name": torch.cuda.get_device_name(index),
                "free_bytes": free,
                "total_bytes": total,
                "loader_budget_bytes": max(0, int(min(free * 0.9, free - 6 * 2**30))),
            }
        )
    models = {}
    for name in MODELS:
        item = {}
        models[name] = item
        try:
            path = resolve(name, "model")
            files = sorted(path.glob("*.safetensors"))
            if not files:
                raise ValueError("No safetensors files found")
            size = sum(p.stat().st_size for p in files)
            item.update(
                checkpoint_bytes=size,
                weight_files=len(files),
                config_sha256=hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
                fits_combined_loader_budget_estimate=size
                <= sum(g["loader_budget_bytes"] for g in hardware),
            )
        except Exception as error:
            item["error"] = str(error)
    return {
        "hardware": hardware,
        "models": models,
        "memory_estimate_scope": "Checkpoint file size versus free-memory budgets; not a guarantee of forward-pass capacity",
    }


def worker(args):
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "model": args.worker, "physical_gpu": args.gpus, "evidence": {}}
    try:
        from wrong_turn.catalog import resolve

        if args.diagnose_cache:
            from wrong_turn.cache_diagnostics import diagnose

            diagnose(resolve(args.worker, "model"), args.worker, report["evidence"])
            report["status"] = "diagnostic_complete"
        else:
            from wrong_turn.validation import smoke

            smoke(resolve(args.worker, "model"), args.worker, report["evidence"])
            report["status"] = "passed"
    except Exception:
        report["error"] = traceback.format_exc()
    report["runtime_source_evidence"] = runtime_sources()
    write(args.output / "report.json", report)
    print(json.dumps({"model": args.worker, "status": report["status"]}), flush=True)
    if report["status"] == "failed":
        print(report.get("error", ""), flush=True)
        return 1
    return 0


def coordinator(args):
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "failed",
        "models": {},
        "source_sha256": {},
        "versions": {},
        "python": sys.version,
    }
    report["gpu_policy"] = (
        "shared_model_parallel" if args.model_parallel else "single_gpu_round_robin"
    )
    report["mode"] = "cache_diagnostics" if args.diagnose_cache else "smoke_validation"
    try:
        for path in sorted(ROOT.rglob("*.py")):
            if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
                continue
            code = path.read_text(encoding="utf-8")
            ast.parse(code)
            if any(
                t.type == tokenize.COMMENT
                for t in tokenize.generate_tokens(io.StringIO(code).readline)
            ):
                raise ValueError("Code comment found: " + str(path))
            report["source_sha256"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        for name in ("torch", "transformers", "accelerate", "numpy", "h5py", "matplotlib"):
            report["versions"][name] = importlib.metadata.version(name)
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
        print("Checking CPU regression tests", flush=True)
        tests = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        (args.output / "tests.log").write_text(tests.stdout + tests.stderr, encoding="utf-8")
        report["tests_returncode"] = tests.returncode
        if tests.returncode:
            raise ValueError("CPU tests failed")
        command = [sys.executable, "-B", str(Path(__file__).resolve())]
        inventory_path = args.output / "inventory.json"
        with (args.output / "inventory.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                command + ["--inventory", "--gpus", args.gpus, "--output", str(inventory_path)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            raise ValueError("GPU inventory failed; inspect inventory.log")
        report["inventory"] = json.loads(inventory_path.read_text())
        devices = args.gpus.split(",")
        for index, name in enumerate(args.models.split(",")):
            gpu = args.gpus if args.model_parallel else devices[index % len(devices)]
            print(f"Checking {name} on GPU {gpu}", flush=True)
            folder = args.output / name
            with (args.output / f"{name}.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    command
                    + ["--worker", name, "--gpus", gpu, "--output", str(folder)]
                    + (["--diagnose-cache"] if args.diagnose_cache else []),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            receipt = folder / "report.json"
            saved = (
                json.loads(receipt.read_text())
                if receipt.is_file()
                else {"status": "failed", "error": "Worker exited without a report"}
            )
            report["models"][name] = {
                "status": saved["status"],
                "returncode": proc.returncode,
                "physical_gpu": gpu,
            }
            print(f"{name}: {saved['status']}", flush=True)
        success = "diagnostic_complete" if args.diagnose_cache else "passed"
        report["status"] = (
            success
            if all(
                x["status"] == success and x["returncode"] == 0 for x in report["models"].values()
            )
            else "failed"
        )
    except Exception:
        report["error"] = traceback.format_exc()
    write(args.output / "summary.json", report)
    package = args.output / "release_adapter_check.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for path in sorted(args.output.rglob("*")):
            if path.is_file() and path != package:
                archive.add(path, arcname=path.relative_to(args.output).as_posix())
    print(json.dumps({"status": report["status"], "package": str(package)}, indent=2), flush=True)
    return 0 if report["status"] in ("passed", "diagnostic_complete") else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--models", default="qwen35_4b,gemma3_4b")
    parser.add_argument("--model-parallel", action="store_true")
    parser.add_argument("--diagnose-cache", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--inventory", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    devices = args.gpus.split(",")
    selected = args.models.split(",")
    if not devices or any(not x.isdigit() for x in devices) or len(set(devices)) != len(devices):
        parser.error("--gpus must list distinct physical GPU numbers")
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(x not in MODELS for x in selected)
    ):
        parser.error("--models must list distinct supported model keys")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.inventory:
        write(args.output, inventory(args))
        return
    raise SystemExit(worker(args) if args.worker else coordinator(args))


if __name__ == "__main__":
    main()
