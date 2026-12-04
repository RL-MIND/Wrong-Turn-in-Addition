from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wrong_turn.mechanism.configuration import (
    load_config,
    model_info,
    read_manifest,
    experiment_tasks,
)
from wrong_turn.mechanism.workers import parse_devices, run_pool
from wrong_turn.protocol import MODELS


def main(stage=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(MODELS), default="qwen3_4b")
    if stage is None:
        parser.add_argument("stage", choices=("all", "mine", "run", "summarize", "validate"))
    else:
        parser.set_defaults(stage=stage)
    parser.add_argument("--model-path", type=Path, default=os.environ.get("MODEL_PATH"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "src/wrong_turn/mechanism/config.json"
    )
    parser.add_argument(
        "--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    )
    parser.add_argument("--generation-batch-size", type=int, default=1)
    parser.add_argument("--source-batch-size", type=int, default=1)
    parser.add_argument("--parallel-conditions", type=int, default=1)
    parser.add_argument("--source-shard-size", type=int, default=32)
    parser.add_argument("--mining-chunk-size", type=int, default=128)
    parser.add_argument(
        "--max-sources",
        type=int,
        default=2000000,
        help="Mining safety budget, including original pool; increase on resume if quotas remain incomplete",
    )
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--routing-only", action="store_true")
    args = parser.parse_args()
    if args.routing_only and args.stage != "summarize":
        parser.error("--routing-only is available only for plotting")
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
    config = load_config(args.config, args.model)
    suffix = Path() if args.model == "qwen3_4b" else Path(args.model)
    root = (args.output_root or Path("results/mechanism") / suffix).resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = (args.data_root or Path("data/cases") / suffix).resolve()
    if args.routing_only:
        from wrong_turn.mechanism.routing_plot import plot_routing_files

        result = plot_routing_files(
            data / "sources.json", root / "summary/routing_sources.csv", root / "summary/figures", config=config
        )
        print(json.dumps(result, indent=2))
        return
    if args.stage in ("all", "mine", "run"):
        devices = parse_devices(args.gpus)
        if args.model in ("qwen3_30b", "qwen38_27b") and ";" not in args.gpus:
            devices = (",".join(devices),)
        if args.model_path is None:
            parser.error("Specify --model-path or set MODEL_PATH")
        provenance = model_info(args.model_path, config, ROOT)
    if args.stage in ("all", "mine"):
        if args.dataset is None and args.model == "qwen3_4b":
            args.dataset = ROOT / "data/raw/num3len10-100000-plus-91113.pkl"
        if args.dataset is not None and not args.dataset.is_file():
            parser.error("The selected dataset does not exist")
        from wrong_turn.mechanism.mining import mine

        mine(
            model_path=str(args.model_path.resolve()),
            config=config,
            devices=devices,
            dataset=args.dataset,
            output=data,
            provenance={**provenance, "dataset": str(args.dataset.resolve()) if args.dataset else "uniform"},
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
                "sources": rows,
                "config": config,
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
