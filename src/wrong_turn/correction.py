import json
import uuid
from pathlib import Path
from .protocol import MODELS
from .baselines.common import questions, atomic


def run(args):
    import torch
    from .baselines.engine import Engine
    from .baselines.evaluate import evaluate_method, summarize

    spec = MODELS[args.model]
    layer_count = {
        "qwen3_4b": 36,
        "qwen3_30b": 48,
        "qwen35_4b": 32,
        "qwen38_27b": 64,
        "gemma3_4b": 34,
    }[args.model]
    profile = {
        "model": spec.name,
        "width": spec.width,
        "length": spec.answer_length,
        "layers": layer_count,
        "entropy": list(spec.entropy_layers),
    }
    rows = questions(args.questions, profile)
    model_path, output = Path(args.model_path), Path(args.output)
    selected = ["original"] + [m for m in args.methods.split(",") if m != "original"]
    allowed = {
        "original",
        "entropy_only",
        "route",
        "target_state",
        "next_state",
        "dual_stream",
        "steering",
        "re_prompting",
    }
    if len(selected) != len(set(selected)) or not set(selected) <= allowed:
        raise ValueError("Unknown or repeated methods")
    protocol = {
        "profile": profile,
        "questions": rows,
        "model_path": str(model_path.resolve()),
        "next_state_rule": "single greedy readback and direct probe argmax",
        "route_cache": "three independent clones; adopt selected complete cache",
    }
    supervised = bool(set(selected) - {"original", "entropy_only", "route"})
    if supervised:
        if args.training_data is None:
            raise ValueError("Supervised methods require registered 4000/1000 training data")
        protocol["training"] = str(Path(args.training_data).resolve())
    target = output / "protocol.json"
    if target.exists():
        saved = json.loads(target.read_text(encoding="utf-8"))
        if {k: v for k, v in saved.items() if k != "run_id"} != protocol:
            raise ValueError("Use a new output directory for a different experiment")
        ident = saved["run_id"]
    else:
        ident = uuid.uuid4().hex
        atomic(target, {**protocol, "run_id": ident})
    if args.summary_only:
        summarize(output, selected, ident)
        return
    engine = Engine(args.model_path, reserve=args.reserve_gib)
    if len(engine.layers) != layer_count:
        raise ValueError("Checkpoint layer count differs from the paper profile")
    probes, alpha = None, None
    if supervised:
        from .baselines.probes import Data, train, load_selected, select_steering_alpha

        data = Data(args.training_data, profile, rows)
        selection = train(engine, data, output / "probes", ident)
        probes = load_selected(output / "probes", selection, engine.device)
        if "steering" in selected:
            alpha = select_steering_alpha(
                engine, data, probes["linear"][0], output / "probes", ident
            )
    for method in selected:
        if method != "route":
            evaluate_method(
                engine, rows, profile, method, output, ident, probes, alpha, args.batch_size
            )
        else:
            if spec.lower_head:
                from .routing import HeadDecoder

                decoder = HeadDecoder(engine, spec)
            else:
                from .recurrent import RecurrentDecoder

                decoder = RecurrentDecoder(
                    engine.model,
                    engine.tok,
                    {
                        "prompt": "Calculate {question}. Only output a number. Don't output commas.",
                        "assistant_prefix": "{question} = ",
                    },
                )
                decoder.prompt_tokens = engine.prompt
            for row in rows:
                path = output / "tasks/route" / f"question_{row['index']:05d}.json"
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved["identity"] != ident or saved["question"] != row["question"]:
                        raise ValueError("Saved result identity mismatch")
                    continue
                with torch.inference_mode():
                    if spec.lower_head:
                        result = decoder.decode(row["question"])
                    else:
                        tokens, events = decoder.decode(row["question"], spec.answer_length, True)
                        result = {
                            "tokens": tokens,
                            "events": [
                                {
                                    **e,
                                    "proposal_id": engine.tok.encode(
                                        e["proposal"], add_special_tokens=False
                                    ),
                                    "chosen_id": engine.tok.encode(
                                        e["chosen"], add_special_tokens=False
                                    ),
                                }
                                for e in events
                            ],
                        }
                result.update(
                    row,
                    identity=ident,
                    method="route",
                    correct=[a == b for a, b in zip(result["tokens"], row["truth"])],
                )
                atomic(path, result)
        summarize(output, selected, ident)
        atomic(output / "completed" / f"{method}.json", {"identity": ident, "questions": len(rows)})
