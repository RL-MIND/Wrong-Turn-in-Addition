import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from .data import source_id, validate_operands
from .datasets import read_questions


QUESTION_FIELDS = ("question", "original_question", "flip_question", "counterfactual_question")
SPLITS = {"train": "train", "validation": "validation", "val": "validation", "test": "test"}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def question(text, spec):
    if not isinstance(text, str) or not re.fullmatch(
        r"\s*\d+\s*\+\s*\d+\s*\+\s*\d+\s*", text, re.ASCII
    ):
        raise ValueError("Unrecognized arithmetic question")
    values = list(map(int, text.split("+")))
    validate_operands(values, spec.width)
    answer = str(sum(values))
    if len(answer) != spec.answer_length:
        raise ValueError("Answer width differs from model profile")
    return source_id(values), " + ".join(map(str, sorted(values))), answer


def records(value, location="$", role="historical", split_file=False):
    if isinstance(value, list):
        for i, row in enumerate(value):
            yield from records(row, f"{location}[{i}]", role, split_file)
    elif isinstance(value, dict):
        if any(field in value for field in QUESTION_FIELDS):
            yield location, role, value
        for key, item in value.items():
            if isinstance(item, (list, dict)):
                selected = SPLITS.get(key, role) if split_file and location == "$" else role
                yield from records(item, f"{location}.{key}", selected, split_file)


def file_records(path, role, spec):
    if role in ("test", "pool"):
        rows = read_questions(
            path, spec.width, spec.answer_length, 1000 if role == "test" else None
        )
        for i, row in enumerate(rows):
            yield f"$[{i}]", role, row
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for i, row in enumerate(csv.DictReader(stream), 2):
                yield f"line:{i}", role, row
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream, 1):
                if line.strip():
                    yield from records(json.loads(line), f"line:{i}", role)
    elif path.suffix == ".json":
        if path.stat().st_size > 64 * 1024**2:
            raise ValueError("JSON exceeds 64 MiB inspection limit; needs streaming schema adapter")
        yield from records(
            json.loads(path.read_text(encoding="utf-8")),
            role=role,
            split_file=path.name == "splits.json",
        )


def create_database(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE sources (source_id TEXT PRIMARY KEY, question TEXT, truth TEXT);"
        "CREATE TABLE artifacts (path TEXT PRIMARY KEY, role TEXT, bytes INTEGER, mtime_ns INTEGER, sha256 TEXT, status TEXT);"
        "CREATE TABLE occurrences (source_id TEXT, path TEXT, location TEXT, field TEXT, role TEXT);"
        "CREATE TABLE pairs (original_id TEXT, counterfactual_id TEXT, path TEXT, location TEXT);"
        "CREATE INDEX occurrence_source ON occurrences(source_id);"
    )
    return connection


def inspect_file(connection, path, role, spec):
    path = Path(path).resolve(strict=True)
    before = path.stat()
    item = {
        "path": str(path),
        "role": role,
        "bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
    }
    connection.execute("SAVEPOINT artifact")
    try:
        if path.suffix in (".h5", ".hdf5"):
            import h5py

            with h5py.File(path, "r") as handle:
                item["datasets"] = []

                def visit(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        if len(item["datasets"]) >= 1000:
                            raise ValueError("HDF5 dataset listing exceeds inspection limit")
                        item["datasets"].append(
                            {"name": name, "shape": list(obj.shape), "dtype": str(obj.dtype)}
                        )

                handle.visititems(visit)
            item["status"] = "activation_metadata_only"
        elif path.suffix not in (".json", ".jsonl", ".csv", ".pkl") or (
            path.suffix == ".pkl" and role not in ("test", "pool")
        ):
            item["status"] = "not_indexed"
        else:
            item["sha256"] = digest(path)
            count = 0
            for location, split, row in file_records(path, role, spec):
                found = {}
                for field in QUESTION_FIELDS:
                    if field not in row or row[field] in (None, ""):
                        continue
                    key, text, truth = question(row[field], spec)
                    answer_field = {
                        "question": "truth",
                        "original_question": "original_answer",
                        "flip_question": "flip_answer",
                        "counterfactual_question": "counterfactual_answer",
                    }[field]
                    supplied = row.get(
                        answer_field, row.get("answer") if field == "question" else None
                    )
                    if supplied is not None and str(supplied) != truth:
                        raise ValueError(f"Arithmetic answer mismatch at {location}.{field}")
                    connection.execute(
                        "INSERT OR IGNORE INTO sources VALUES (?,?,?)", (key, text, truth)
                    )
                    connection.execute(
                        "INSERT INTO occurrences VALUES (?,?,?,?,?)",
                        (key, str(path), location, field, split),
                    )
                    found[field] = key
                    count += 1
                original = found.get("original_question", found.get("question"))
                if original:
                    for field in ("flip_question", "counterfactual_question"):
                        if field in found:
                            connection.execute(
                                "INSERT INTO pairs VALUES (?,?,?,?)",
                                (original, found[field], str(path), location),
                            )
            item.update(status="indexed" if count else "no_recognized_questions", occurrences=count)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Source changed during indexing")
    except Exception as error:
        connection.execute("ROLLBACK TO artifact")
        item.update(status="failed", error=str(error), occurrences=0)
    connection.execute("RELEASE artifact")
    connection.execute(
        "INSERT INTO artifacts VALUES (?,?,?,?,?,?)",
        (str(path), role, before.st_size, before.st_mtime_ns, item.get("sha256"), item["status"]),
    )
    return item


def overlap_report(connection):
    parents = {row[0]: row[0] for row in connection.execute("SELECT source_id FROM sources")}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for left, right in connection.execute("SELECT original_id,counterfactual_id FROM pairs"):
        a, b = find(left), find(right)
        parents[max(a, b)] = min(a, b)
    groups = {}
    for key, role in connection.execute("SELECT DISTINCT source_id,role FROM occurrences"):
        groups.setdefault(find(key), set()).add(role)
    collisions = []
    for key, roles in sorted(groups.items()):
        splits = sorted(roles & {"train", "validation", "test"})
        if len(splits) > 1:
            collisions.append({"family_id": key, "splits": splits})
    duplicate_files = [
        {
            "sha256": sha,
            "paths": [
                p[0]
                for p in connection.execute(
                    "SELECT path FROM artifacts WHERE sha256=? ORDER BY path", (sha,)
                )
            ],
        }
        for sha, in connection.execute(
            "SELECT sha256 FROM artifacts WHERE sha256 IS NOT NULL GROUP BY sha256 HAVING COUNT(*)>1"
        )
    ]
    return {
        "source_count": len(parents),
        "family_count": len(groups),
        "split_collisions": collisions,
        "duplicate_files": duplicate_files,
        "scope": "Observed explicit splits and recognized original/counterfactual fields only; not proof of complete experimental separation",
    }


def index_model(destination, spec, registered, historical):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    paths, missing = {}, []
    for directory in historical:
        directory = Path(directory)
        if not directory.exists():
            missing.append(str(directory))
            continue
        for path in sorted(directory.rglob("*")):
            if (
                path.is_file()
                and not path.is_symlink()
                and path.suffix in (".json", ".jsonl", ".csv", ".pkl", ".h5", ".hdf5")
            ):
                paths[path.resolve()] = "historical"
    for role, path in registered.items():
        paths[Path(path).resolve(strict=True)] = role
    connection = create_database(destination / "sources.sqlite3")
    report = {"files": [], "missing_paths": missing, "release_data_validated": False}
    try:
        for path, role in sorted(paths.items()):
            print(f"INDEX {path}", flush=True)
            report["files"].append(inspect_file(connection, path, role, spec))
        report.update(overlap_report(connection))
        report["file_status_counts"] = dict(Counter(item["status"] for item in report["files"]))
        report["role_source_counts"] = dict(
            connection.execute(
                "SELECT role,COUNT(DISTINCT source_id) FROM occurrences GROUP BY role"
            )
        )
        report["status"] = "indexed_with_open_items"
        connection.commit()
    finally:
        connection.close()
    (destination / "index.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report
