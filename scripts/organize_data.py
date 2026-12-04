import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def organize(args):
    from wrong_turn.catalog import load, register_many, root
    from wrong_turn.datasets import select_equivalent_tests
    from wrong_turn.protocol import MODELS

    layout = json.loads((ROOT / "configs/legacy_inputs.json").read_text(encoding="utf-8"))
    report = {"status": "incomplete", "catalog_root": str(root()), "models": {}, "issues": []}
    registrations = []
    existing = load()["entries"]
    for name, spec in MODELS.items():
        plan = layout[name]
        item = {"historical": [], "missing_paths": [], "registered_roles": []}
        report["models"][name] = item
        model = args.models_root / plan["model_directory"]
        if (model / "config.json").is_file():
            config = json.loads((model / "config.json").read_text(encoding="utf-8"))
            text_config = config.get("text_config", config)
            expected_layers = {
                "qwen3_4b": 36,
                "qwen3_30b": 48,
                "qwen35_4b": 32,
                "qwen38_27b": 64,
                "gemma3_4b": 34,
            }[name]
            if text_config.get("num_hidden_layers") != expected_layers:
                report["issues"].append(
                    {
                        "model": name,
                        "role": "model",
                        "error": "Checkpoint layer count differs from paper profile",
                    }
                )
            else:
                registrations.append(dict(model=name, role="model", path=model))
                item["registered_roles"].append("model")
                item["config_sha256"] = hashlib.sha256(
                    (model / "config.json").read_bytes()
                ).hexdigest()
        else:
            item["missing_paths"].append(str(model))
        paths = [args.legacy_root / p for p in plan["tests"]]
        if plan.get("original_test"):
            paths.append(args.original_data_root / plan["original_test"])
        old = existing.get(f"{name}/test")
        if old:
            paths.append(Path(old["path"]))
        item["missing_paths"].extend(str(p) for p in paths if not p.is_file())
        try:
            selected, aliases, problems = select_equivalent_tests(
                paths, spec.width, spec.answer_length
            )
            item["invalid_test_candidates"] = problems
            item["equivalent_test_paths"] = aliases
            if selected:
                if old and str(Path(old["path"]).resolve()) in aliases:
                    selected = Path(old["path"])
                registrations.append(dict(model=name, role="test", path=selected, checksum=True))
                item["registered_roles"].append("test")
                item["canonical_test"] = str(selected)
            else:
                report["issues"].append(
                    {
                        "model": name,
                        "role": "test",
                        "error": "No valid frozen 1000-question file located",
                    }
                )
        except ValueError as error:
            report["issues"].append(
                {
                    "model": name,
                    "role": "test",
                    "error": str(error),
                    "candidate_paths": [str(p) for p in paths if p.exists()],
                }
            )
        if plan.get("original_pool"):
            pool = args.original_data_root / plan["original_pool"]
            if pool.is_file():
                registrations.append(dict(model=name, role="pool", path=pool, checksum=True))
                item["registered_roles"].append("pool")
            else:
                item["missing_paths"].append(str(pool))
                report["issues"].append(
                    {"model": name, "role": "pool", "error": "Original pool file not located"}
                )
        for relative in plan["historical"]:
            path = args.legacy_root / relative
            if path.exists():
                item["historical"].append(
                    {"path": str(path), "status": "historical_not_validated_for_release"}
                )
            else:
                item["missing_paths"].append(str(path))
        if "model" not in item["registered_roles"]:
            report["issues"].append(
                {"model": name, "role": "model", "error": "Model path not registered"}
            )
    catalog = register_many(registrations)
    from wrong_turn.catalog import resolve

    for name, item in report["models"].items():
        if "test" in item["registered_roles"]:
            resolve(name, "test")
    history = {
        "version": 1,
        "models": {name: row["historical"] for name, row in report["models"].items()},
    }
    temporary = root() / "historical.local.json.tmp"
    temporary.write_text(json.dumps(history, indent=2), encoding="utf-8")
    temporary.replace(root() / "historical.local.json")
    report["registered_entries"] = len(catalog["entries"])
    report["raw_files_copied"] = 0
    report["raw_files_removed"] = 0
    report["status"] = "registered_with_open_items" if report["issues"] else "registered"
    return report, catalog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", required=True, type=Path)
    parser.add_argument("--models-root", required=True, type=Path)
    parser.add_argument("--original-data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        for name in ("legacy_root", "models_root", "original_data_root"):
            setattr(args, name, getattr(args, name).resolve(strict=True))
        report, catalog = organize(args)
        (args.output / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    except Exception:
        report = {"status": "failed", "error": traceback.format_exc()}
    report["source_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__).resolve(),
            ROOT / "configs/legacy_inputs.json",
            ROOT / "src/wrong_turn/catalog.py",
            ROOT / "src/wrong_turn/datasets.py",
        ]
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    package = args.output / "release_data_check.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        for name in ("report.json", "catalog.json"):
            if (args.output / name).is_file():
                archive.add(args.output / name, arcname=name)
    print(json.dumps({"status": report["status"], "package": str(package)}, indent=2))
    if report["status"] == "failed":
        print(report["error"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
