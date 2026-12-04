from __future__ import annotations
from collections import Counter
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import queue
import random
import time
import traceback
from .sampling import (
    answer_and_carries,
    canonical_question,
    source_key,
    first_error,
    same_column_flip,
    make_triplet,
    expected_counts,
    coverage,
    validate_manifest,
    cells,
)
from .workers import digest, parse_devices


def proposed_transition(question, generation, position, cohort, seed):
    (answer, carries) = answer_and_carries(question)
    before = carries[position]
    if cohort == "first_error":
        if first_error(generation, answer) != position or len(generation) <= position:
            return None
        observed = generation[position]
        if observed not in "0123456789":
            return None
        step = int(observed) - int(answer[position])
        after = before + step
        if abs(step) != 1 or after not in (0, 1, 2):
            return None
    elif generation[: position + 1] == answer[: position + 1]:
        if before == 1:
            after = (
                2
                if position == 0
                else 0 if random.Random(str([seed, source_key(question), position])).randrange(2) == 0 else 2
            )
        else:
            after = 1
    else:
        return None
    return (before, after)


def _candidate_records(items, generations, need, config):
    (proposals, counters) = ([], Counter())
    for item, generation in zip(items, generations):
        question = item["question"]
        (answer, _) = answer_and_carries(question)
        counters["original_generations"] += 1
        if len(answer) != config["answer_digits"]:
            counters["answer_width_excluded"] += 1
            continue
        for position in config["positions"]:
            cohort = (
                "correct" if generation[: position + 1] == answer[: position + 1] else "first_error"
            )
            transition = proposed_transition(
                question, generation, position, cohort, config["sampling_seed"]
            )
            if transition is None:
                continue
            (a, b) = transition
            key = (position, cohort, a, b)
            if key not in need:
                continue
            flip = same_column_flip(question, position, b)
            if flip is None:
                counters["same_column_flip_unavailable"] += 1
                continue
            proposals.append(
                {
                    "question": question,
                    "generation": generation,
                    "position": position,
                    "cohort": cohort,
                    "target_carry": b,
                    "flip": flip,
                    "origin": item["origin"],
                    "selection_index": item["index"],
                }
            )
    return (proposals, counters)


def _mining_worker(device, model_path, config, batch_size, incoming, outgoing):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        from .model import Model

        model = Model(model_path, config, batch_size)
        outgoing.put(("ready", device, None))
        while True:
            task = incoming.get()
            if task is None:
                return
            (task_id, items, need) = task
            generations = model.generate([item["question"] for item in items])
            (proposals, counters) = _candidate_records(
                items, generations, set(map(tuple, need)), config
            )
            unique_flips = sorted({r["flip"]["question"] for r in proposals})
            flip_outputs = dict(zip(unique_flips, model.generate(unique_flips)))
            accepted = []
            for proposal in proposals:
                flip_generation = flip_outputs[proposal["flip"]["question"]]
                if (
                    flip_generation[: proposal["position"] + 1]
                    != proposal["flip"]["answer"][: proposal["position"] + 1]
                ):
                    counters["case_c_not_prefix_correct"] += 1
                    continue
                accepted.append(make_triplet(**proposal, flip_generation=flip_generation))
            counters["counterfactual_generations"] = len(unique_flips)
            evidence = [{**item, "generation": text} for (item, text) in zip(items, generations)]
            outgoing.put(
                (
                    "done",
                    task_id,
                    {
                        "rows": accepted,
                        "counts": dict(counters),
                        "original_generations": evidence,
                        "counterfactual_generations": flip_outputs,
                    },
                )
            )
    except BaseException:
        outgoing.put(("error", device, traceback.format_exc()))
        raise


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mine(
    *,
    model_path,
    config,
    devices,
    dataset,
    output,
    provenance,
    batch_size=16,
    chunk_size=128,
    max_sources=2000000,
):
    devices = parse_devices(devices)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if chunk_size < 1 or max_sources < 1:
        raise ValueError("Mining budgets must be positive")
    lock = root / ".active.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Mining lock already exists: {lock}") from exc
    os.close(fd)
    processes = []
    try:
        identity = digest(
            {
                "provenance": provenance,
                "config": config,
                "chunk_size": chunk_size,
                "generation_batch_size": batch_size,
            }
        )
        state_path = root / "checkpoint.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["identity"] != identity:
                raise RuntimeError(
                    "Mining checkpoint belongs to different code/configuration/inputs"
                )
        else:
            state = {"identity": identity, "next_index": 0, "rows": [], "seen": [], "counts": {}}
        validate_manifest(state["rows"], require_complete=False, config=config)
        counts = Counter(
            (
                (r["answer_position"], r["cohort"], r["carry_from"], r["carry_to"])
                for r in state["rows"]
            )
        )
        expected = expected_counts(config)
        (root / "_SUCCESS").unlink(missing_ok=True)
        if dataset is None:
            original_pool = []
        else:
            with Path(dataset).open("rb") as stream:
                raw = pickle.load(stream)
            if not isinstance(raw, list) or any(
                (not isinstance(row, (list, tuple)) or len(row) != 3 for row in raw)
            ):
                raise ValueError("The original pickle must be a list of three-operand rows")
            original_pool = [canonical_question(" + ".join(map(str, row))) for row in raw]
            if any(len(q.split("+")[0].strip()) != config["operand_digits"] for q in original_pool):
                raise ValueError("Dataset operand width differs from the selected model")
            random.Random(config["sampling_seed"]).shuffle(original_pool)
        seen = set(state["seen"])
        used_questions = {
            q for row in state["rows"] for q in (row["original_question"], row["flip_question"])
        }
        used_arithmetic = {tuple(sorted(map(int, q.split("+")))) for q in used_questions}

        def source_at(index):
            if index < len(original_pool):
                return (original_pool[index], "91113_pool")
            rng = random.Random(
                f"{config['sampling_seed']}:supplement:{index - len(original_pool)}"
            )
            return (
                " + ".join((str(rng.randrange(10 ** (config["operand_digits"] - 1), 10 ** config["operand_digits"])) for _ in range(3))),
                "uniform_supplement",
            )

        context = mp.get_context("spawn")
        (incoming, outgoing) = (context.Queue(), context.Queue())
        need = [key for (key, value) in expected.items() if counts[key] < value]
        if need:
            for device in devices:
                process = context.Process(
                    target=_mining_worker,
                    args=(device, model_path, config, batch_size, incoming, outgoing),
                )
                process.start()
                processes.append(process)
        while need and state["next_index"] < max_sources:
            jobs = []
            for _ in range(4 * len(devices)):
                items = []
                start = state["next_index"]
                while len(items) < chunk_size and state["next_index"] < max_sources:
                    index = state["next_index"]
                    state["next_index"] += 1
                    (question, origin) = source_at(index)
                    key = source_key(question)
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append({"question": question, "origin": origin, "index": index})
                if items:
                    jobs.append((start, items, need))
            for job in jobs:
                incoming.put(job)
            done = {}
            last_progress = time.monotonic()
            while len(done) < len(jobs):
                try:
                    (kind, task_id, payload) = outgoing.get(timeout=0.5)
                    if kind == "error":
                        raise RuntimeError(f"Mining GPU {task_id}:\n{payload}")
                    if kind == "done":
                        if task_id in done:
                            raise RuntimeError("Duplicate mining task result")
                        done[task_id] = payload
                except queue.Empty:
                    if any((p.exitcode not in (None, 0) for p in processes)):
                        raise RuntimeError("Mining worker died")
                    if not any((p.is_alive() for p in processes)):
                        raise RuntimeError("All mining workers stopped unexpectedly")
                if time.monotonic() - last_progress >= 30:
                    print(f"mining: {len(done)}/{len(jobs)} chunks in current wave", flush=True)
                    last_progress = time.monotonic()
            for task_id in sorted(done):
                result = done[task_id]
                total = Counter(state["counts"])
                total.update(result["counts"])
                state["counts"] = dict(total)
                candidates = sorted(
                    result["rows"],
                    key=lambda row: (
                        row["selection_index"],
                        random.Random(str([config["sampling_seed"], row["source"], row["answer_position"]])).random(),
                    ),
                )
                for row in candidates:
                    key = (
                        row["answer_position"],
                        row["cohort"],
                        row["carry_from"],
                        row["carry_to"],
                    )
                    canonical_pair = {
                        tuple(sorted(map(int, row[name].split("+"))))
                        for name in ("original_question", "flip_question")
                    }
                    if counts[key] >= expected[key] or canonical_pair & used_arithmetic:
                        continue
                    state["rows"].append(row)
                    counts[key] += 1
                    used_arithmetic.update(canonical_pair)
            state["seen"] = sorted(seen)
            _atomic_json(state_path, state)
            table = coverage(state["rows"], config)
            _write_table(root / "coverage.csv", table)
            need = [key for (key, value) in expected.items() if counts[key] < value]
            print(
                f"mining: examined={state['next_index']} selected={len(state['rows'])}/{sum(expected.values())} missing_strata={len(need)}",
                flush=True,
            )
        for _ in processes:
            incoming.put(None)
        for process in processes:
            process.join(timeout=10)
            if process.is_alive() or process.exitcode != 0:
                raise RuntimeError("Mining worker did not finish cleanly")
        validate_manifest(state["rows"], require_complete=True, config=config)
        rows = sorted(
            state["rows"],
            key=lambda row: (
                row["answer_position"],
                row["cohort"],
                row["carry_transition"],
                row["source"],
            ),
        )
        _atomic_json(root / "sources.json", rows)
        _write_table(root / "cells.csv", [cell for row in rows for cell in cells(row)])
        metadata = {
            "identity": identity,
            "provenance": provenance,
            "config": config,
            "sources": len(rows),
            "cells": 3 * len(rows),
            "examined": state["next_index"],
            "case_c_prefix_correct": True,
            "natural_first_error_A_only_in_first_error_cohort": True,
        }
        _atomic_json(root / "manifest.json", metadata)
        _atomic_json(root / "_SUCCESS", metadata)
        return metadata
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        lock.unlink(missing_ok=True)
