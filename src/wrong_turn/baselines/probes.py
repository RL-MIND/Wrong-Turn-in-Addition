import copy
import gc
from pathlib import Path
import numpy as np
import h5py
import torch
from torch import nn
from .common import read, atomic, atomic_torch, identity, sha, labels


def make_probe(kind, width):
    if kind == "linear":
        return nn.Linear(width, 10)
    return nn.Sequential(
        nn.Linear(width, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 1 if kind == "carry" else 10),
    )


class Data:

    def __init__(self, root, profile, tests):
        self.root = Path(root)
        self.length = profile["length"]
        self.layers = profile["layers"]
        if not (self.root / "COMPLETE.json").is_file():
            raise RuntimeError(f"Data extraction not complete: {self.root}")
        split = read(self.root / "splits.json")
        if len(split["train"]) != 4000 or len(split["validation"]) != 1000:
            raise ValueError("Expected a 4000/1000 source split")
        rows = split["train"] + split["validation"]
        self.rows = sorted(rows, key=lambda r: r["sample_idx"])
        self.sids = [int(r["sample_idx"]) for r in self.rows]
        if len(set(self.sids)) != 5000:
            raise ValueError("Source splits overlap")
        test_keys = {tuple(sorted(map(int, r["question"].split("+")))) for r in tests}
        train_keys = {tuple(sorted(map(int, r["question"].split("+")))) for r in rows}
        if test_keys & train_keys or len(train_keys) != 5000:
            raise ValueError("Question leakage or duplicate training question")
        train_ids = {int(r["sample_idx"]) for r in split["train"]}
        self.train = np.tile([s in train_ids for s in self.sids], self.length)
        self.truth = np.array(
            [int(r["truth"][p]) for p in range(self.length) for r in self.rows], dtype=np.int64
        )
        self.raw = np.array(
            [
                labels(r["question"], p, self.length)[0]
                for p in range(self.length)
                for r in self.rows
            ],
            dtype=np.int64,
        )
        self.carry = np.array(
            [
                labels(r["question"], p, self.length)[1]
                for p in range(self.length)
                for r in self.rows
            ],
            dtype=np.float32,
        )
        self.order = {}
        observed = []
        with h5py.File(self.root / "natural.h5", "r") as f:
            smap = dict(
                zip(map(int, f["samples/sample_idx"][:]), map(int, f["samples/source_data_idx"][:]))
            )
            if any((smap[r["sample_idx"]] != r["source_data_idx"] for r in self.rows)):
                raise ValueError("H5 source ID differs from splits")
            for p in range(self.length + 1):
                name = "extra" if p == self.length else f"pos_{p}"
                g = f["all_token_results"][name]
                ids = list(map(int, g["sample_indices"][:]))
                if len(set(ids)) != len(ids) or set(ids) != set(self.sids):
                    raise ValueError(f"{name}: missing/duplicate sample IDs")
                lookup = {s: i for (i, s) in enumerate(ids)}
                self.order[name] = np.array([lookup[s] for s in self.sids])
                shape = g["flows"].shape
                if shape[1] != self.layers + 1:
                    raise ValueError(f"{name}: expected embedding + decoder layers")
                self.width = shape[2]
                if p < self.length:
                    gt = g["gt_chars"].asstr()[:][self.order[name]]
                    if list(gt) != [r["truth"][p] for r in self.rows]:
                        raise ValueError("GT/source misalignment")
                    observed.extend(g["inputs"].asstr()[:][self.order[name]])
        self.observed = np.array(observed)
        wrong = (self.observed != self.truth.astype(str)).reshape(self.length, 5000)
        self.keep = np.ones_like(wrong, dtype=bool)
        for s in range(5000):
            errors = np.flatnonzero(wrong[:, s])
            self.keep[errors[1:], s] = False
        self.keep = self.keep.reshape(-1)
        records = self.root / "token_alignment.jsonl"
        with records.open(encoding="utf-8") as stream:
            for line in stream:
                r = __import__("json").loads(line)
                if r["abandon_reason"] is None and (
                    r["answer_token_indices"] != list(range(self.length))
                    or r["extra_token_indices"] != [self.length]
                ):
                    raise RuntimeError(
                        "Noncontiguous numeric trajectory: needs token-index replay before probe training"
                    )

    def features(self, layer, engine, next_state=False, normalize=True):
        x = np.empty((self.length * 5000, self.width), dtype=np.float32)
        with h5py.File(self.root / "natural.h5", "r") as f:
            for p in range(self.length):
                k = p + int(next_state)
                name = "extra" if k == self.length else f"pos_{k}"
                x[p * 5000 : (p + 1) * 5000] = f["all_token_results"][name]["flows"][:, layer, :][
                    self.order[name]
                ]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite training features")
        return engine.normalized_cpu(x) if layer == self.layers and normalize else x


def fit(probe, x, y, tm, vm, regression, device):
    torch.manual_seed(20260924)
    train = torch.utils.data.TensorDataset(torch.from_numpy(x[tm]), torch.from_numpy(y[tm]))
    loader = torch.utils.data.DataLoader(train, batch_size=512, shuffle=True)
    (vx, vy) = (x[vm], y[vm])
    opt = torch.optim.Adam(probe.parameters(), lr=0.001)
    best = float("inf") if regression else -1.0
    state = None
    stale = 0
    history = []
    for epoch in range(100):
        probe.train()
        for bx, by in loader:
            (bx, by) = (bx.to(device), by.to(device))
            opt.zero_grad(set_to_none=True)
            z = probe(bx)
            loss = (
                nn.functional.mse_loss(z[:, 0], by)
                if regression
                else nn.functional.cross_entropy(z, by)
            )
            loss.backward()
            opt.step()
        probe.eval()
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(vx), 512):
                z = probe(torch.from_numpy(vx[i : i + 512]).to(device)).cpu().numpy()
                total += (
                    float(((z[:, 0] - vy[i : i + 512]) ** 2).sum())
                    if regression
                    else float((z.argmax(-1) == vy[i : i + 512]).sum())
                )
        score = total / len(vy)
        history.append(dict(epoch=epoch + 1, validation=score))
        improved = score < best - 1e-06 if regression else score > best
        if improved:
            best = score
            state = {k: v.detach().cpu().clone() for (k, v) in probe.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= 8:
            break
    return (best, state, history)


def train(engine, data, output, run_identity):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output / "selection.json"
    if selection_path.exists():
        result = read(selection_path)
        if result["identity"] != run_identity:
            raise ValueError("Training identity changed")
        return result
    records = []
    device = engine.device
    for layer in range(1, data.layers + 1):
        jobs = ["raw", "carry"] + (["target", "next", "linear"] if layer == data.layers else [])
        pending = [k for k in jobs if not (output / f"{k}_L{layer}.pt").exists()]
        x = data.features(layer, engine) if pending else None
        for kind in jobs:
            path = output / f"{kind}_L{layer}.pt"
            if path.exists():
                payload = torch.load(path, map_location="cpu", weights_only=True)
                if payload["identity"] != run_identity:
                    raise ValueError("Checkpoint identity changed")
            else:
                local = (
                    data.features(layer, engine, next_state=True)
                    if kind == "next"
                    else data.features(layer, engine, normalize=False) if kind == "linear" else x
                )
                mask = np.ones(len(data.truth), dtype=bool) if kind == "next" else data.keep
                y = data.raw if kind == "raw" else data.carry if kind == "carry" else data.truth
                torch.manual_seed(20260924 + layer)
                probe = make_probe(kind, data.width).to(device)
                (score, state, history) = fit(
                    probe, local, y, data.train & mask, ~data.train & mask, kind == "carry", device
                )
                payload = dict(
                    identity=run_identity,
                    kind=kind,
                    layer=layer,
                    width=data.width,
                    score=score,
                    state=state,
                    history=history,
                )
                atomic_torch(path, payload)
                del probe, local
                gc.collect()
            records.append(dict(kind=kind, layer=layer, score=payload["score"], file=path.name))
            print(f"TRAIN {kind} L{layer} validation={payload['score']:.6f}", flush=True)
        del x
        gc.collect()
    selected = {}
    for kind in ("raw", "carry", "target", "next", "linear"):
        items = [r for r in records if r["kind"] == kind]
        selected[kind] = min(
            items, key=lambda r: (r["score"] if kind == "carry" else -r["score"], r["layer"])
        )
    result = dict(identity=run_identity, selected=selected, delta=0.1)
    atomic(output / "layer_validation.json", records)
    atomic(selection_path, result)
    return result


def load_selected(output, selection, device):
    probes = {}
    for kind, item in selection["selected"].items():
        payload = torch.load(Path(output) / item["file"], map_location="cpu", weights_only=True)
        if payload["identity"] != selection["identity"]:
            raise ValueError("Probe identity mismatch")
        p = make_probe(kind, payload["width"]).to(device)
        p.load_state_dict(payload["state"])
        p.eval().requires_grad_(False)
        probes[kind] = (p, item["layer"])
    return probes


@torch.no_grad()
def select_steering_alpha(engine, data, probe, output, run_identity):
    path = Path(output) / "steering_alpha.json"
    if path.exists():
        value = read(path)
        if value["identity"] != run_identity:
            raise ValueError("Alpha identity mismatch")
        return value["alpha"]
    x = data.features(data.layers, engine, normalize=False)
    x = x[~data.train]
    y = data.truth[~data.train]
    records = []
    for alpha in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        correct = []
        for i in range(0, len(x), 32):
            h = torch.from_numpy(x[i : i + 32]).to(engine.device)
            j = probe(h).argmax(-1)
            native = h.to(engine.norm.weight.dtype)
            edited = native + probe.weight[j].to(native.dtype) * alpha
            predicted = engine.project(edited).argmax(-1).cpu().tolist()
            correct.extend((t == engine.ids[int(g)] for (t, g) in zip(predicted, y[i : i + 32])))
        arr = np.array(correct).reshape(data.length, 1000)
        records.append(
            dict(
                alpha=alpha,
                question_accuracy=float(arr.all(0).mean()),
                token_accuracy=float(arr.mean()),
            )
        )
    best = max(records, key=lambda r: (r["question_accuracy"], r["token_accuracy"], -r["alpha"]))
    atomic(
        path,
        dict(
            identity=run_identity,
            alpha=best["alpha"],
            validation=records,
            selection="1000 validation natural trajectories; final-block additive probe direction; no test tuning",
        ),
    )
    return best["alpha"]
