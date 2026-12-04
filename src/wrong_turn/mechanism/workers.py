from __future__ import annotations
import hashlib
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import traceback
import uuid


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def parse_devices(text):
    devices = tuple((piece.strip() for piece in text.split(",")))
    if not 1 <= len(devices) <= 8 or any((not x for x in devices)):
        raise ValueError("Specify 1 to 8 devices in CUDA_VISIBLE_DEVICES")
    if len(set(devices)) != len(devices):
        raise ValueError("Repeated physical GPU identifiers are not allowed")
    return devices


def source_tasks(source_ids, *, stage, shard_size, payload=None):
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    ids = sorted(source_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("A source may occur only once per stage")
    return [
        {
            "id": f"{stage}-{i // shard_size:06d}",
            "cost": len(ids[i : i + shard_size]),
            "stage": stage,
            "source_ids": ids[i : i + shard_size],
            "payload": dict(payload or {}),
        }
        for i in range(0, len(ids), shard_size)
    ]


def _files(directory):
    return {
        p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.relative_to(directory).as_posix() != "receipt.json"
    }


def validate_receipt(directory, identity, task):
    try:
        receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Incomplete task output: {directory}") from exc
    if receipt.get("identity") != identity or receipt.get("task_hash") != digest(task):
        raise RuntimeError(f"Task output belongs to a different protocol or input: {directory}")
    if receipt.get("files") != _files(directory):
        raise RuntimeError(f"Task output checksum mismatch: {directory}")
    return receipt


def _worker(device, factory_path, factory_kwargs, pending, events, stopped, root, identity):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    task = None
    try:
        (module_name, symbol) = factory_path.split(":", 1)
        factory = getattr(importlib.import_module(module_name), symbol)
        handler = factory(**factory_kwargs)
        events.put(("ready", device, None))
        while not stopped.is_set():
            task = pending.get()
            if task is None:
                break
            started = time.monotonic()
            events.put(("started", device, task["id"]))
            destination = Path(root) / "tasks" / task["id"]
            temporary = Path(root) / "partial" / (task["id"] + "-" + uuid.uuid4().hex)
            temporary.mkdir(parents=True)
            summary = handler(task, temporary)
            receipt = {
                "identity": identity,
                "task_hash": digest(task),
                "task_id": task["id"],
                "device": device,
                "elapsed_seconds": time.monotonic() - started,
                "summary": summary,
                "files": _files(temporary),
            }
            (temporary / "receipt.json").write_text(
                json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8"
            )
            temporary.rename(destination)
            events.put(("done", device, task["id"]))
            task = None
        events.put(("exited", device, None))
    except BaseException:
        stopped.set()
        events.put(
            (
                "error",
                device,
                {"task": None if task is None else task["id"], "traceback": traceback.format_exc()},
            )
        )
        raise


def run_pool(*, tasks, devices, factory, factory_kwargs, output_root, provenance):
    devices = parse_devices(",".join(devices))
    if not tasks:
        raise ValueError("Refuse an empty experiment")
    names = [t["id"] for t in tasks]
    if len(names) != len(set(names)):
        raise ValueError("Task IDs must be unique")
    for name in names:
        if not name or any(
            (
                c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                for c in name
            )
        ):
            raise ValueError(f"Unsafe task id: {name!r}")
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".active.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Run lock exists: {lock}; check for a live run before clearing a stale lock"
        ) from exc
    os.close(descriptor)
    processes = []
    try:
        identity_data = {
            "provenance": provenance,
            "factory": factory,
            "factory_kwargs": factory_kwargs,
            "tasks": tasks,
        }
        identity = digest(identity_data)
        protocol_file = root / "run_identity.json"
        if protocol_file.exists():
            old = json.loads(protocol_file.read_text(encoding="utf-8"))
            if old.get("identity") != identity:
                raise RuntimeError(
                    "Output root contains a different experiment; use a new run directory"
                )
        else:
            protocol_file.write_text(
                json.dumps({"identity": identity, **identity_data}, indent=2, allow_nan=False),
                encoding="utf-8",
            )
        (root / "_SUCCESS").unlink(missing_ok=True)
        (root / "tasks").mkdir(exist_ok=True)
        outstanding = []
        for task in tasks:
            directory = root / "tasks" / task["id"]
            if directory.exists():
                validate_receipt(directory, identity, task)
            else:
                outstanding.append(task)
        if outstanding:
            outstanding.sort(key=lambda t: (-float(t.get("cost", 1)), t["id"]))
            context = mp.get_context("spawn")
            (pending, events) = (context.Queue(), context.Queue())
            stopped = context.Event()
            for task in outstanding:
                pending.put(task)
            for _ in devices:
                pending.put(None)
            for device in devices:
                process = context.Process(
                    target=_worker,
                    args=(
                        device,
                        factory,
                        factory_kwargs,
                        pending,
                        events,
                        stopped,
                        str(root),
                        identity,
                    ),
                )
                process.start()
                processes.append(process)
            completed = set()
            last_progress = time.monotonic()
            while len(completed) < len(outstanding):
                try:
                    (kind, device, item) = events.get(timeout=0.5)
                    if kind == "error":
                        raise RuntimeError(
                            f"GPU {device}, task {item['task']}:\n{item['traceback']}"
                        )
                    if kind == "done":
                        if item in completed:
                            raise RuntimeError(f"Duplicate completed task: {item}")
                        completed.add(item)
                        print(
                            f"completed {len(completed)}/{len(outstanding)} task={item} GPU={device}",
                            flush=True,
                        )
                except queue.Empty:
                    if any((p.exitcode not in (None, 0) for p in processes)):
                        raise RuntimeError("A GPU worker exited unsuccessfully")
                    if not any((p.is_alive() for p in processes)):
                        raise RuntimeError("GPU workers exited before every task completed")
                if time.monotonic() - last_progress >= 30:
                    print(
                        f"progress: {len(completed)}/{len(outstanding)} tasks complete", flush=True
                    )
                    last_progress = time.monotonic()
            for process in processes:
                process.join(timeout=5)
                if process.is_alive() or process.exitcode != 0:
                    raise RuntimeError("GPU worker did not finish cleanly")
        receipts = [validate_receipt(root / "tasks" / task["id"], identity, task) for task in tasks]
        (root / "_SUCCESS").write_text(
            json.dumps({"identity": identity, "tasks": len(tasks)}), encoding="utf-8"
        )
        return receipts
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        lock.unlink(missing_ok=True)
