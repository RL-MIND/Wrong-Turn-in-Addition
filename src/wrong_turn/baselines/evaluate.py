from pathlib import Path
import csv
import numpy as np
import torch
from .common import atomic, read, candidates, entropy_choice, dual_choice


@torch.no_grad()
def decode(engine, question, profile, method, probes=None, alpha=None, candidate_batch=3):
    seq = engine.prompt(question)
    tokens = []
    events = []
    probes = probes or {}
    length = profile["length"]
    final = profile["layers"]
    for pos in range(length):
        needed = (
            [probes["target"][1]]
            if method in ("target_state", "re_prompting")
            else sorted({probes["raw"][1], probes["carry"][1]}) if method == "dual_stream" else []
        )
        (z, states) = engine.forward([seq], needed)
        native = int(z[0].argmax())
        chosen = native
        detail = {}
        if method == "entropy_only" and 1 <= pos < length - 1 and (native in engine.inverse):
            d = engine.inverse[native]
            ds = candidates(d)
            scores = {}
            for i in range(0, 3, candidate_batch):
                block = ds[i : i + candidate_batch]
                ent = engine.entropies([seq + [engine.ids[c]] for c in block], profile["entropy"])
                scores.update(zip(block, ent))
            picked = entropy_choice(d, scores)
            chosen = engine.ids[picked]
            detail = {"candidate_entropies": scores, "route_used": False}
        elif method in ("target_state", "re_prompting"):
            (probe, layer) = probes["target"]
            h = states[layer]
            if layer == final:
                h = engine.normalized(h)
            picked = int(probe(h.float().to(next(probe.parameters()).device)).argmax(-1))
            if method == "target_state":
                chosen = engine.ids[picked]
            elif engine.ids[picked] != native:
                prefix = "".join(tokens)
                suffix = (
                    " That step looks incorrect. Let's re-do just this step: "
                    + question
                    + " = "
                    + prefix
                )
                retry = seq + [native] + engine.tok.encode(suffix, add_special_tokens=False)
                (retry_logits, _) = engine.forward([retry])
                chosen = int(retry_logits[0].argmax())
                detail = {"reprompted": True, "trigger_probe_digit": picked}
        elif method == "dual_stream":
            estimates = {}
            for kind in ("raw", "carry"):
                (probe, layer) = probes[kind]
                h = states[layer]
                if layer == final:
                    h = engine.normalized(h)
                value = probe(h.float().to(next(probe.parameters()).device))
                estimates[kind] = int(value.argmax(-1)) if kind == "raw" else float(value[0, 0])
            proposal = engine.inverse.get(native, -1)
            chosen = engine.ids[dual_choice(estimates["raw"], estimates["carry"], proposal)]
            detail = {**estimates, "delta": 0.1}
        elif method == "next_state":
            (probe, layer) = probes["next"]
            (_, hidden) = engine.forward([seq + [native]], [layer])
            h = engine.normalized(hidden[layer])
            picked = int(probe(h.float().to(next(probe.parameters()).device)).argmax(-1))
            chosen = engine.ids[picked]
            detail = {"readback_token_id": native, "next_state_rule": "greedy_readback_once"}
        elif method == "steering":
            (probe, _) = probes["linear"]
            (corrected, _) = engine.forward([seq], steering=(alpha, probe))
            chosen = int(corrected[0].argmax())
            detail = {"alpha": alpha, "actual_block_intervention": True}
        decoded = engine.tok.decode([chosen])
        tokens.append(decoded)
        seq.append(chosen)
        events.append(
            dict(
                position=pos,
                proposal=engine.tok.decode([native]),
                chosen=decoded,
                proposal_id=native,
                chosen_id=chosen,
                **detail,
            )
        )
        if chosen in engine.eos:
            tokens.extend([""] * (length - len(tokens)))
            break
    return dict(tokens=tokens, events=events)


def evaluate_method(
    engine,
    questions,
    profile,
    method,
    output,
    run_identity,
    probes=None,
    alpha=None,
    candidate_batch=3,
):
    root = Path(output) / "tasks" / method
    for row in questions:
        path = root / f"question_{row['index']:05d}.json"
        if path.exists():
            saved = read(path)
            if saved["identity"] != run_identity or saved["question"] != row["question"]:
                raise ValueError(f"Existing task identity mismatch: {path}")
            continue
        result = decode(engine, row["question"], profile, method, probes, alpha, candidate_batch)
        result.update(row)
        result["identity"] = run_identity
        result["method"] = method
        result["correct"] = [a == b for (a, b) in zip(result["tokens"], row["truth"])]
        atomic(path, result)
        print(f"EVAL {method} {row['index'] + 1}/{len(questions)} saved", flush=True)


def summarize(output, methods, run_identity):
    output = Path(output)
    rows = []
    rng = np.random.default_rng(20260924)
    base = {
        int(p.stem.split("_")[-1]): read(p)
        for p in (output / "tasks/original").glob("question_*.json")
    }
    for method in methods:
        current = {
            int(p.stem.split("_")[-1]): read(p)
            for p in (output / "tasks" / method).glob("question_*.json")
        }
        common = sorted(set(base) & set(current))
        if not common:
            continue
        if any(
            (
                base[i]["identity"] != run_identity or current[i]["identity"] != run_identity
                for i in common
            )
        ):
            raise ValueError("Summary contains incompatible tasks")
        b = np.array([base[i]["correct"] for i in common], dtype=bool)
        c = np.array([current[i]["correct"] for i in common], dtype=bool)
        (n, width) = b.shape
        repaired = (~b & c).sum()
        harmed = (b & ~c).sum()
        bq = b.all(1)
        cq = c.all(1)
        entry = dict(
            method=method,
            n_questions=n,
            n_digits=n * width,
            preliminary=n != 1000,
            token_accuracy=float(c.mean()),
            question_accuracy=float(cq.mean()),
            modified_rate=sum(
                (e["chosen_id"] != e["proposal_id"] for i in common for e in current[i]["events"])
            )
            / (n * width),
            tp_correction=float(repaired / (~b).sum()) if (~b).sum() else None,
            fp_preservation=float(1 - harmed / b.sum()) if b.sum() else None,
            repaired_tokens=int(repaired),
            harmed_tokens=int(harmed),
            repaired_questions=int((~bq & cq).sum()),
            harmed_questions=int((bq & ~cq).sum()),
        )
        ix = rng.integers(0, n, size=(2000, n))
        measures = {
            "token_accuracy": c.mean(1),
            "question_accuracy": cq.astype(float),
            "token_delta": c.mean(1) - b.mean(1),
            "question_delta": cq.astype(float) - bq.astype(float),
        }
        for name, values in measures.items():
            (low, high) = np.quantile(values[ix].mean(1), [0.025, 0.975])
            entry[name + "_ci95_low"] = float(low)
            entry[name + "_ci95_high"] = float(high)
        rows.append(entry)
    atomic(output / "summary.json", rows)
    if rows:
        tmp = output / "table_correction.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(output / "table_correction.csv")
    return rows
