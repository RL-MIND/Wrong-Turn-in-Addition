import json
from pathlib import Path
import pickle
import re
from .data import source_id, validate_operands


class ArithmeticUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f"Expected plain arithmetic records, not pickle class {module}.{name}")


def normalize_questions(raw, width, length, count=None):
    if not isinstance(raw, list):
        raise ValueError("Expected a list of question records")
    rows, seen = [], set()
    for index, record in enumerate(raw):
        if isinstance(record, (list, tuple)):
            values, supplied = list(record), None
        elif isinstance(record, dict):
            text = record.get("question")
            if not isinstance(text, str) or not re.fullmatch(
                r"\s*\d+\s*\+\s*\d+\s*\+\s*\d+\s*", text, re.ASCII
            ):
                raise ValueError(f"Invalid addition question at row {index}")
            values = list(map(int, text.split("+")))
            supplied = record.get("truth", record.get("answer"))
            if supplied is None:
                raise ValueError(f"Missing arithmetic answer at row {index}")
        else:
            raise ValueError(f"Unsupported question record at row {index}")
        validate_operands(values, width)
        truth = str(sum(values))
        if len(truth) != length or (supplied is not None and str(supplied) != truth):
            raise ValueError(f"Incorrect answer or answer width at row {index}")
        key = source_id(values)
        if key in seen:
            raise ValueError(f"Permutation-equivalent question repeated at row {index}")
        seen.add(key)
        rows.append(
            {
                "index": index,
                "question": " + ".join(map(str, values)),
                "truth": truth,
                "source_id": key,
            }
        )
    if count is not None and len(rows) != count:
        raise ValueError(f"Expected {count} frozen questions, found {len(rows)}")
    return rows


def read_questions(path, width, length, count=None):
    path = Path(path)
    if path.suffix == ".pkl":
        with path.open("rb") as stream:
            raw = ArithmeticUnpickler(stream).load()
    elif path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("Question input must be JSON or a plain-record pickle")
    return normalize_questions(raw, width, length, count)


def question_set(rows):
    return frozenset(row["source_id"] for row in rows)


def select_equivalent_tests(paths, width, length, count=1000):
    candidates, problems = [], []
    for path in sorted({Path(p).resolve() for p in paths}):
        if not path.is_file():
            continue
        try:
            rows = read_questions(path, width, length, count)
            candidates.append((path, rows))
        except Exception as error:
            problems.append({"path": str(path), "error": str(error)})
    if not candidates:
        return None, [], problems
    sets = {question_set(rows) for path, rows in candidates}
    if len(sets) != 1:
        raise ValueError("Multiple distinct frozen test sets found; no automatic test replacement")
    selected, rows = candidates[0]
    return selected, [str(path) for path, _ in candidates], problems
