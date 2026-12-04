import hashlib
import json
import os
from pathlib import Path


def root():
    return Path(
        os.environ.get("WRONG_TURN_DATA", Path(__file__).resolve().parents[2] / "data")
    ).resolve()


def load():
    path = root() / "catalog.local.json"
    return json.loads(path.read_text()) if path.exists() else {"version": 1, "entries": {}}


def resolve(model, role):
    entry = load()["entries"].get(f"{model}/{role}")
    if entry is None:
        if model == "qwen3_4b" and role == "pool":
            from .public_data import bundled_pool

            return bundled_pool()
        raise ValueError(f"Register {model}/{role} with the data command first")
    path = Path(entry["path"])
    if not path.exists():
        raise FileNotFoundError(path)
    if entry["kind"] == "file":
        stat = path.stat()
        if stat.st_size != entry["bytes"] or stat.st_mtime_ns != entry["mtime_ns"]:
            raise ValueError(f"Registered file changed: {model}/{role}")
    return path


def describe(model, role, path, checksum=False):
    path = Path(path).resolve(strict=True)
    if not model or not role or any(x in model + role for x in ("/", "\\", "..")):
        raise ValueError("Model and role must be simple names")
    key = f"{model}/{role}"
    entry = {"path": str(path), "kind": "directory" if path.is_dir() else "file"}
    if path.is_file():
        entry.update(bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
        if checksum:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b""):
                    digest.update(block)
            entry["sha256"] = digest.hexdigest()
    return key, entry


def register_many(records):
    entries = dict(describe(**record) for record in records)
    if len(entries) != len(records):
        raise ValueError("Repeated model/role in one registration")
    root().mkdir(parents=True, exist_ok=True)
    lock = root() / ".catalog.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        data = load()
        for key, entry in entries.items():
            existing = data["entries"].get(key)
            if existing is not None:
                shared = set(existing) & set(entry)
                if any(existing[k] != entry[k] for k in shared):
                    raise ValueError("Existing canonical entry differs: " + key)
                entry = {**existing, **entry}
            data["entries"][key] = entry
        temporary = root() / "catalog.local.json.tmp"
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(root() / "catalog.local.json")
        return data
    finally:
        lock.unlink()


def register(model, role, path, checksum=False):
    data = register_many([dict(model=model, role=role, path=path, checksum=checksum)])
    return data["entries"][f"{model}/{role}"]
