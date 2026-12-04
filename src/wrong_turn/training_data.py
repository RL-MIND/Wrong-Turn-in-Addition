import json
from pathlib import Path
import sqlite3
from .data_index import digest
from .datasets import normalize_questions, read_questions, question_set


def validate_split(raw, split, tests, spec, train_count=4000, validation_count=1000):
    rows = normalize_questions(raw, spec.width, spec.answer_length, train_count + validation_count)
    if any(
        type(row.get("dataset_index")) is not int or row["dataset_index"] != i
        for i, row in enumerate(raw)
    ):
        raise ValueError("Expected dataset_index to identify its original training-question row")
    if set(split) != {"train", "validation"}:
        raise ValueError("Expected explicit train and validation index lists")
    for role, count in (("train", train_count), ("validation", validation_count)):
        ids = split[role]
        if not isinstance(ids, list) or len(ids) != count or any(type(i) is not int for i in ids):
            raise ValueError("Invalid split index type or count: " + role)
    ids = split["train"] + split["validation"]
    if len(set(ids)) != len(rows) or set(ids) != set(range(len(rows))):
        raise ValueError("Split IDs overlap, are missing, or exceed training-question bounds")
    if question_set(rows) & question_set(tests):
        raise ValueError(
            "Training/validation overlaps the frozen test, including operand permutations"
        )
    for i, row in enumerate(rows):
        row.update(sample_idx=i, source_data_idx=raw[i]["dataset_index"])
    return {
        role: [{**rows[i], "split": role} for i in split[role]] for role in ("train", "validation")
    }


def historical_overlap(database, rows, training_root):
    database = Path(database).resolve(strict=True)
    training_root = Path(training_root).resolve(strict=True)
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    try:
        parents = {key: key for key, in connection.execute("SELECT source_id FROM sources")}

        def find(key):
            parents.setdefault(key, key)
            while parents[key] != key:
                parents[key] = parents[parents[key]]
                key = parents[key]
            return key

        for a, b in connection.execute("SELECT original_id,counterfactual_id FROM pairs"):
            a, b = find(a), find(b)
            parents[max(a, b)] = min(a, b)
        selected = {
            find(row["source_id"]): row["source_id"] for row in rows if row["split"] != "test"
        }
        family_roles = {}
        for row in rows:
            family_roles.setdefault(find(row["source_id"]), set()).add(row["split"])
        split_collisions = [
            {"family_id": key, "splits": sorted(roles)}
            for key, roles in sorted(family_roles.items())
            if len(roles) > 1
        ]
        collisions = set()
        for key, filename in connection.execute(
            "SELECT DISTINCT source_id,path FROM occurrences WHERE role='historical'"
        ):
            if Path(filename).resolve().is_relative_to(training_root):
                continue
            family = find(key)
            if family in selected:
                collisions.add((selected[family], filename))
        changes = []
        for filename, size, mtime in connection.execute(
            "SELECT path,bytes,mtime_ns FROM artifacts WHERE status='indexed'"
        ):
            path = Path(filename)
            if not path.is_file() or (path.stat().st_size, path.stat().st_mtime_ns) != (
                size,
                mtime,
            ):
                changes.append(filename)
        return {
            "recognized_historical_overlap_count": len(collisions),
            "source_family_split_collisions": split_collisions,
            "recognized_historical_overlaps": [
                {"source_id": key, "path": path} for key, path in sorted(collisions)
            ],
            "changed_index_inputs": changes,
            "scope": "Recognized source families in the supplied index; unparsed files and missing schemas remain outside coverage",
        }
    finally:
        connection.close()


def prepare(source, test_path, database, destination, spec):
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    paths = {
        name: source / name
        for name in ("training_questions.json", "split.json", "test_questions.json")
    }
    paths["registered_test"] = Path(test_path).resolve(strict=True)
    before = {name: digest(path) for name, path in paths.items()}
    raw = json.loads(paths["training_questions.json"].read_text())
    split = json.loads(paths["split.json"].read_text())
    tests = read_questions(paths["registered_test"], spec.width, spec.answer_length, 1000)
    old_tests = read_questions(paths["test_questions.json"], spec.width, spec.answer_length, 1000)
    if question_set(old_tests) != question_set(tests):
        raise ValueError("Historical supervised test differs from the registered frozen test")
    prepared = validate_split(raw, split, tests, spec)
    audit = historical_overlap(
        database,
        prepared["train"] + prepared["validation"] + [{**row, "split": "test"} for row in tests],
        source,
    )
    report = {
        "status": "blocked",
        "counts": {k: len(v) for k, v in prepared.items()},
        "test_count": len(tests),
        "frozen_test_matches": True,
        "direct_train_validation_test_disjoint": True,
        "historical_audit": audit,
        "inputs": {
            name: {"path": str(path), "sha256": before[name]} for name, path in paths.items()
        },
        "features_reused": False,
        "release_training_ready": False,
    }
    if before != {name: digest(path) for name, path in paths.items()}:
        raise ValueError("Training inputs changed during preparation")
    if (
        audit["recognized_historical_overlap_count"]
        or audit["changed_index_inputs"]
        or audit["source_family_split_collisions"]
    ):
        return report
    destination.mkdir(parents=True, exist_ok=False)
    target = destination / "splits.json"
    target.write_text(json.dumps(prepared, indent=2), encoding="utf-8")
    report.update(
        status="question_splits_prepared",
        destination=str(destination),
        output_sha256=digest(target),
    )
    (destination / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
