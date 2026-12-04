import json
from pathlib import Path
import numpy as np
import h5py
import torch


@torch.inference_mode()
def trajectory(engine, question, length):
    sequence = engine.prompt(question)
    states, tokens = [], []
    embedding = {}

    def capture(module, args, kwargs):
        value = args[0] if args else kwargs["hidden_states"]
        embedding["value"] = value[:, -1].detach().float().cpu()

    handle = engine.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for position in range(length + 1):
            embedding.clear()
            logits, hidden = engine.forward([sequence], range(1, len(engine.layers) + 1))
            if "value" not in embedding:
                raise ValueError("Native decoder input was not captured")
            state = torch.stack(
                [embedding["value"][0]]
                + [
                    hidden[layer][0].detach().float().cpu()
                    for layer in range(1, len(engine.layers) + 1)
                ]
            )
            if not torch.isfinite(state).all():
                raise ValueError("Nonfinite exported feature")
            states.append(state.numpy())
            if position == length:
                break
            token = int(logits[0].argmax())
            if token not in engine.inverse:
                return {
                    "status": "unsupported_trajectory",
                    "position": position,
                    "token_id": token,
                    "tokens_before_failure": tokens,
                    "reason": "Full-vocabulary greedy proposal is not one single digit; no restricted decoding or padding is substituted",
                }
            tokens.append(token)
            sequence.append(token)
    finally:
        handle.remove()
    return {
        "status": "captured",
        "token_ids": tokens,
        "digits": [str(engine.inverse[token]) for token in tokens],
        "states": states,
    }


def write_features(destination, rows, engine, length):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "incomplete",
        "requested": len(rows),
        "captured": 0,
        "failures": [],
        "full_vocabulary_greedy": True,
        "extra_readback": True,
    }
    temporary = destination / "natural.partial.h5"
    with h5py.File(temporary, "w") as handle, (destination / "token_alignment.jsonl").open(
        "w", encoding="utf-8"
    ) as audit:
        samples = handle.create_group("samples")
        samples.create_dataset("sample_idx", data=[r["sample_idx"] for r in rows])
        samples.create_dataset("source_data_idx", data=[r["source_data_idx"] for r in rows])
        groups = handle.create_group("all_token_results")
        ready = False
        for index, row in enumerate(rows):
            print(f"FEATURE {index+1}/{len(rows)} source={row['sample_idx']}", flush=True)
            result = trajectory(engine, row["question"], length)
            if result["status"] != "captured":
                report["failures"].append({"sample_idx": row["sample_idx"], **result})
                continue
            if not ready:
                for position in range(length + 1):
                    group = groups.create_group(
                        "extra" if position == length else f"pos_{position}"
                    )
                    shape = result["states"][position].shape
                    group.create_dataset("flows", shape=(len(rows), *shape), dtype="float32")
                    group.create_dataset("sample_indices", data=[r["sample_idx"] for r in rows])
                    group.create_dataset(
                        "gt_chars", shape=(len(rows),), dtype=h5py.string_dtype("utf-8")
                    )
                    group.create_dataset(
                        "inputs", shape=(len(rows),), dtype=h5py.string_dtype("utf-8")
                    )
                ready = True
            for position in range(length + 1):
                group = groups["extra" if position == length else f"pos_{position}"]
                group["flows"][index] = result["states"][position]
                group["gt_chars"][index] = row["truth"][position] if position < length else ""
                group["inputs"][index] = result["digits"][position] if position < length else ""
            audit.write(
                json.dumps(
                    {
                        "sample_idx": row["sample_idx"],
                        "source_id": row["source_id"],
                        "abandon_reason": None,
                        "answer_token_indices": list(range(length)),
                        "extra_token_indices": [length],
                        "token_ids": result["token_ids"],
                    }
                )
                + "\n"
            )
            report["captured"] += 1
    if report["captured"] == len(rows) and rows:
        temporary.replace(destination / "natural.h5")
        report["status"] = "features_captured"
    (destination / "capture.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
