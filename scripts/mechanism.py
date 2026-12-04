from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wrong_turn.mechanism.provenance import (
    load_config,
    model_provenance,
    read_manifest,
    sha256,
    experiment_tasks,
)
from wrong_turn.mechanism.workers import parse_devices, run_pool, digest


def main():
    parser = argparse.ArgumentParser(description="Main-model paper mechanism experiments")
    parser.add_argument("stage", choices=("all", "mine", "run", "summarize", "validate"))
    parser.add_argument("--model-path", type=Path, default=os.environ.get("MODEL_PATH"))
    parser.add_argument("--dataset", type=Path, help="Original num3len10-100000-plus-91113.pkl")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mechanism.json")
    parser.add_argument(
        "--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""), help="1--8 physical GPU IDs"
    )
    parser.add_argument("--generation-batch-size", type=int, default=16)
    parser.add_argument("--source-batch-size", type=int, default=8)
    parser.add_argument("--parallel-conditions", type=int, default=4)
    parser.add_argument("--source-shard-size", type=int, default=32)
    parser.add_argument("--mining-chunk-size", type=int, default=128)
    parser.add_argument(
        "--max-sources",
        type=int,
        default=2000000,
        help="Mining safety budget, including original pool; increase on resume if quotas remain incomplete",
    )
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.generation_batch_size,
            args.source_batch_size,
            args.parallel_conditions,
            args.source_shard_size,
            args.mining_chunk_size,
            args.max_sources,
        )
        < 1
    ):
        parser.error("Batch sizes, shard sizes, and mining budget must be positive")
    config = load_config(args.config)
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    from wrong_turn.catalog import root as catalog_root, resolve

    data = (args.data_root or catalog_root() / "qwen3_4b" / "mechanism").resolve()
    if args.stage in ("all", "mine", "run"):
        devices = parse_devices(args.gpus)
        if args.model_path is None:
            args.model_path = resolve("qwen3_4b", "model")
        provenance = model_provenance(args.model_path, config, ROOT)
    if args.stage in ("all", "mine"):
        args.dataset = args.dataset or resolve("qwen3_4b", "pool")
        if args.dataset is None or not args.dataset.is_file():
            parser.error("Mining requires --dataset pointing to the original 91113 pickle")
        from wrong_turn.mechanism.mining import mine

        mine(
            model_path=str(args.model_path.resolve()),
            config=config,
            devices=devices,
            dataset=args.dataset,
            output=data,
            provenance={**provenance, "original_dataset_sha256": sha256(args.dataset)},
            batch_size=args.generation_batch_size,
            chunk_size=args.mining_chunk_size,
            max_sources=args.max_sources,
        )
    if args.stage in ("all", "run", "validate"):
        (rows, metadata) = read_manifest(data)
        if metadata["config"] != config:
            raise RuntimeError("Data manifest was made with a different scientific protocol")
    if args.stage == "validate":
        print(
            json.dumps({"sources": len(rows), "cells": 3 * len(rows), "complete": True}, indent=2)
        )
    if args.stage in ("all", "run"):
        old = metadata["provenance"]
        for field in ("model_files", "packages", "attention_implementation", "code"):
            if old[field] != provenance[field]:
                raise RuntimeError(f"Mining/measurement provenance mismatch: {field}")
        tasks = experiment_tasks(rows, args.source_shard_size)
        kwargs = {
            "model_path": str(args.model_path.resolve()),
            "config": config,
            "manifest": str(data / "sources.json"),
            "batch_size": args.source_batch_size,
            "parallel_conditions": args.parallel_conditions,
        }
        run_pool(
            tasks=tasks,
            devices=devices,
            factory="wrong_turn.mechanism.measurements:make_worker",
            factory_kwargs=kwargs,
            output_root=root / "experiments",
            provenance={
                **provenance,
                "manifest_sha256": sha256(data / "sources.json"),
                "config_sha256": digest(config),
            },
        )
    if args.stage in ("all", "summarize"):
        from wrong_turn.mechanism.summary import summarize

        result = summarize(
            run_root=root / "experiments",
            manifest=data,
            config=config,
            output=root / "summary",
            make_figures=not args.no_figures,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
