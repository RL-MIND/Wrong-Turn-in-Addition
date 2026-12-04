from ..protocol import candidates, entropy_only as entropy_choice
import hashlib
import json
import math
from pathlib import Path

PROMPT = "Calculate {question}. Only output a number. Don't output commas."


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def questions(path, profile):
    from ..datasets import read_questions

    return read_questions(path, profile["width"], profile["length"], count=1000)


def dual_choice(raw, carry, proposal, delta=0.1):
    phi = max(carry, 0.0)
    if any(
        (
            (raw + c) % 10 == proposal
            for c in range(math.floor(phi - delta), math.floor(phi + delta) + 1)
        )
    ):
        return proposal
    return (raw + math.floor(phi)) % 10


def labels(question, pos, length):
    nums = [int(x) for x in question.split("+")]
    power = length - pos - 1
    raw = sum((n // 10**power % 10 for n in nums)) % 10
    carry = sum((n % 10**power for n in nums)) / 10**power if power else 0.0
    return (raw, carry)


def atomic_torch(path, payload):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
