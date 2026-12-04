from __future__ import annotations
import hashlib
import csv
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
from .sampling import POSITIONS, expected_counts, validate_manifest, cells


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["protocol"] != "paper_release_v1" or tuple(config["positions"]) != POSITIONS:
        raise ValueError("This suite is frozen to claim1--3 at positions 0,1,3,6,9")
    if config["quota_per_cohort_position_transition"] != 200:
        raise ValueError("Every applicable stratum requires exactly 200 sources")
    if config["suffix_compensation"] or config["head_based_sample_selection"]:
        raise ValueError("Suffix edits and head-conditioned sampling are forbidden")
    if (
        config["claim3"]["error_basin"]
        or config["inference_time_correction"]
        or config["claim2"]["raw_sum_flip"]
    ):
        raise ValueError("Error-basin, correction, and raw-sum-flip are excluded in this version")
    if config["claim1"]["lambdas"] != [0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        raise ValueError("Steering lambda grid differs from the user-confirmed setting")
    if config["claim1"]["steering_sites"] != [
        {"layer": 24, "kind": "attention"},
        {"layer": 34, "kind": "mlp"},
        {"layer": 36, "kind": "mlp"},
    ]:
        raise ValueError("Steering sites differ from the mechanism configuration")
    if config["claim2"].get("head_scan_modes") != ["full_pattern"]:
        raise ValueError("Claim2 must retain the attention distribution patch with recipient V")
    if config["claim1"]["margin"] != "logit(C_target_GT) - logit(original_target_GT)":
        raise ValueError("Target margin must use the two ground-truth digits, Flip minus original")
    frozen = {
        ("model",): "Qwen3-4B-Instruct-2507",
        ("operand_digits",): 10,
        ("answer_digits",): 11,
        ("cohorts",): ["first_error", "correct"],
        ("carry_transitions",): [[0, 1], [1, 0], [1, 2], [2, 1]],
        ("pos0_excluded_transitions",): [[0, 1], [1, 0]],
        ("source_disjoint_across_positions_and_cohorts",): True,
        ("prompt",): "Calculate {question}. Only output a number. Don't output commas.",
        ("assistant_prefix",): "{question} = ",
        ("enable_thinking",): False,
        ("generation", "max_new_tokens"): 32,
        ("claim1", "layers_one_based"): list(range(1, 37)),
        ("claim1", "components"): ["attention", "mlp"],
        ("claim1", "patch_direction"): "C_to_original",
        ("claim1", "component_kind"): "module_output_before_residual_addition",
        ("claim1", "rescue_cohort"): "first_error",
        ("claim1", "induction_cohort"): "correct",
        ("claim2", "routing_layer_one_based"): 34,
        ("claim2", "heads_zero_based"): [24, 27],
        ("claim2", "head_groups"): [[24], [27], [24, 27]],
        ("claim2", "scan_all_layers"): True,
        ("claim2", "scan_all_L34_heads"): True,
        ("claim3", "endpoints"): ["next_gt_margin", "vocabulary_entropy"],
        ("claim3", "next_gt_margin"): "GT digit logit minus greatest other digit logit",
        ("bootstrap_repeats",): 5000,
        ("primary_position",): 1,
        ("report_all_positions_separately",): True,
    }
    for path, expected in frozen.items():
        observed = config
        for key in path:
            observed = observed[key]
        if observed != expected:
            raise ValueError(f"Frozen protocol field differs: {'.'.join(path)}")
    if config["generation"]["do_sample"] or not config["generation"]["full_vocabulary"]:
        raise ValueError("Natural generations must use full-vocabulary greedy decoding")
    if sum(expected_counts().values()) != 7200:
        raise AssertionError("Unexpected quota total")
    return config


def model_provenance(model_path, config, repository_root):
    root = Path(model_path).resolve()
    observed = json.loads((root / "config.json").read_text(encoding="utf-8"))
    for key, expected in config["architecture"].items():
        if observed.get(key) != expected:
            raise ValueError(
                f"Model config mismatch: {key}={observed.get(key)!r}; expected {expected!r}"
            )
    paths = sorted(
        {
            p
            for pattern in (
                "*.json",
                "*.safetensors",
                "pytorch_model*.bin",
                "*.model",
                "merges.txt",
                "vocab.json",
            )
            for p in root.glob(pattern)
            if p.is_file()
        }
    )
    if not any((p.suffix in {".safetensors", ".bin"} for p in paths)):
        raise FileNotFoundError("No local model weights found")
    hashes = {}
    for path in paths:
        print(f"fingerprint model file: {path.name}", flush=True)
        hashes[path.name] = sha256(path)
    repo = Path(repository_root)
    code = sorted((repo / "src" / "wrong_turn").rglob("*.py"))
    code += sorted((repo / "scripts").glob("*.py"))
    versions = {}
    for package in ("torch", "transformers", "numpy", "accelerate"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unavailable"
    if versions["torch"] == "unavailable" or versions["transformers"] == "unavailable":
        raise RuntimeError(
            "Install requirements.txt in a model-compatible environment before a model run"
        )
    return {
        "model_label": config["model"],
        "model_files": hashes,
        "code": {p.relative_to(repo).as_posix(): sha256(p) for p in code},
        "packages": versions,
        "attention_implementation": "eager",
    }


def read_manifest(path):
    root = Path(path)
    for name in ("_SUCCESS", "sources.json", "manifest.json", "cells.csv", "coverage.csv"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    metadata = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if sha256(root / "sources.json") != metadata["sources_sha256"]:
        raise RuntimeError("Manifest source checksum mismatch")
    rows = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    expected_coverage = validate_manifest(rows)
    with (root / "coverage.csv").open(encoding="utf-8", newline="") as stream:
        observed_coverage = list(csv.DictReader(stream))
    if observed_coverage != [{k: str(v) for (k, v) in r.items()} for r in expected_coverage]:
        raise RuntimeError("Coverage CSV disagrees with the validated sources")
    expected_cells = {
        (row["source"], cell["case"]): {k: str(v) for (k, v) in cell.items()}
        for row in rows
        for cell in cells(row)
    }
    with (root / "cells.csv").open(encoding="utf-8", newline="") as stream:
        for cell in csv.DictReader(stream):
            if expected_cells.pop((cell["source"], cell["case"]), None) != cell:
                raise RuntimeError("Cell CSV differs from reconstructed A/B/C")
    if expected_cells:
        raise RuntimeError("Cell CSV is incomplete")
    return (rows, metadata)


def experiment_tasks(rows, shard_size=32):
    from .workers import source_tasks

    result = []
    for stage in ("claim1", "claim23"):
        for position in POSITIONS:
            for cohort in ("first_error", "correct"):
                source_ids = [
                    row["source"]
                    for row in rows
                    if row["answer_position"] == position and row["cohort"] == cohort
                ]
                for task in source_tasks(
                    source_ids, stage=f"{stage}_p{position}_{cohort}", shard_size=shard_size
                ):
                    task["stage"] = stage
                    task["cost"] *= (3 if stage == "claim23" else 1) * (100 + position)
                    result.append(task)
    return result
