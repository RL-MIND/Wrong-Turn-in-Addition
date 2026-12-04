from __future__ import annotations
import csv
import json
from pathlib import Path
from .sampling import validate_manifest, cells


def load_config(path, model="qwen3_4b"):
    from ..protocol import MODELS

    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if model == "qwen3_4b":
        return config
    spec = MODELS[model]
    layers, heads = {
        "qwen3_30b": (48, 32),
        "qwen35_4b": (32, 16),
        "qwen38_27b": (64, 24),
        "gemma3_4b": (34, 8),
    }[model]
    config.update(
        model=spec.name,
        architecture={"num_hidden_layers": layers, "num_attention_heads": heads},
        operand_digits=spec.width,
        answer_digits=spec.answer_length,
        positions=[p for p in config["positions"] if p < spec.width],
        primary_position=3 if spec.innovation_layers else 1,
        supplemental_pool=f"uniform independent natural {spec.width}-digit operands, fixed seed",
    )
    config["claim1"].update(layers_one_based=list(range(1, layers + 1)), steering_sites=[])
    config["claim2"].pop("scan_all_L34_heads", None)
    low, high = spec.lower_head, spec.higher_head
    config["claim2"].update(
        routing_layer_one_based=low[0] if low else None,
        heads_zero_based=[low[1], high[1]] if low else [],
        head_groups=[[low[1]], [high[1]], [low[1], high[1]]] if low else [],
        head_scan_layers_one_based=list(range(1, layers + 1)) if low else [],
        head_scan_modes=["full_pattern"] if low else [],
        innovation_layers=list(spec.innovation_layers),
    )
    return config


def recurrent_conditions(config):
    layers = config["claim2"].get("innovation_layers", [])
    if not layers:
        return []
    groups = [([layer], "post_state") for layer in layers]
    groups += [(layers, kind) for kind in
               ("post_state", "pre_state", "decay", "write", "delta", "conv")]
    return [(f"{a}_from_{b}_recurrent_{kind}_" + "_".join(map(str, group)), a, b, kind, group)
            for a, b in (("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"))
            for group, kind in groups]


def model_info(model_path, config, repository_root):
    root = Path(model_path).resolve()
    observed = json.loads((root / "config.json").read_text(encoding="utf-8"))
    observed = observed.get("text_config", observed)
    for key, expected in config["architecture"].items():
        if observed.get(key) != expected:
            raise ValueError(
                f"Model config mismatch: {key}={observed.get(key)!r}; expected {expected!r}"
            )
    if not any(root.glob("*.safetensors")) and not any(root.glob("pytorch_model*.bin")):
        raise FileNotFoundError("No local model weights found")
    return {"model_path": str(root), "model_label": config["model"]}


def read_manifest(path):
    root = Path(path)
    for name in ("_SUCCESS", "sources.json", "manifest.json", "cells.csv", "coverage.csv"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    metadata = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    expected_coverage = validate_manifest(rows, config=metadata["config"])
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
        for position in sorted({row["answer_position"] for row in rows}):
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
