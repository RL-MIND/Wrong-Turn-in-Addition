import hashlib
import os
from pathlib import Path
import shutil
import tempfile


POOL_PATH = "data/raw/num3len10-100000-plus-91113.pkl"
POOL_SHA256 = "700275e6ec7238a62643d66b88c03f69f3d72fe129bf28583b7db98b86211d3c"


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            value.update(chunk)
    return value.hexdigest()


def bundled_pool():
    path = Path(__file__).resolve().parents[2] / POOL_PATH
    if not path.is_file() or checksum(path) != POOL_SHA256:
        raise ValueError("Bundled question pool is missing or differs from its published checksum")
    return path


def install_verified(source, destination, expected):
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_file() or checksum(source) != expected:
        raise ValueError("Source question pool does not match the verified dataset")
    if destination.exists():
        if destination.is_symlink() or checksum(destination) != expected:
            raise ValueError("Existing destination differs; refusing to overwrite")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pool-", dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        shutil.copyfile(source, temporary)
        if checksum(temporary) != expected:
            raise ValueError("Question pool changed during copy")
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def relocate_catalog(destination):
    import json
    from .catalog import root, load, describe

    root().mkdir(parents=True, exist_ok=True)
    lock = root() / ".catalog.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        data = load()
        previous = data["entries"].get("qwen3_4b/pool")
        if previous and previous.get("sha256") != POOL_SHA256:
            raise ValueError("Existing registered pool has a different or unverified checksum")
        key, entry = describe("qwen3_4b", "pool", destination, checksum=True)
        if entry["sha256"] != POOL_SHA256:
            raise ValueError("Installed pool checksum differs")
        data["entries"][key] = entry
        temporary = root() / "catalog.local.json.tmp"
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(root() / "catalog.local.json")
    finally:
        lock.unlink()
