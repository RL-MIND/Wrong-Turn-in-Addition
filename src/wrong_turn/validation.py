import copy
import gc
import hashlib
from pathlib import Path
import torch
from .baselines.common import PROMPT
from .baselines.engine import Engine
from .baselines.evaluate import decode
from .portable import capture_all_attention_logits
from .protocol import MODELS, candidates, head_correction
from .recurrent import RecurrentDecoder, assert_cache_equal
from .routing import HeadDecoder


def synthetic_question(width):
    return " + ".join((digits * 3)[:width] for digits in ("9713138890", "5336394197", "9510206902"))


def compare(left, right, label, record, atol=0.05, rtol=0.01):
    left = torch.as_tensor(left).detach().float().cpu()
    right = torch.as_tensor(right).detach().float().cpu()
    if left.shape != right.shape:
        raise ValueError(label + ": different shapes")
    record[label] = {
        "max_abs_error": float((left - right).abs().max()),
        "atol": atol,
        "rtol": rtol,
        "passed": bool(torch.allclose(left, right, atol=atol, rtol=rtol)),
    }
    if not record[label]["passed"]:
        raise ValueError(label + ": cached and independent replay differ")


def head_checks(engine, spec, question, decoder, report):
    prompt = engine.prompt(question)
    ids = torch.tensor([prompt], device=engine.device)
    initial = engine.model(
        input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, return_dict=True
    )
    first = int(initial.logits[0, -1].argmax())
    if first not in engine.inverse:
        raise ValueError("Smoke question did not start with a digit")
    prefix = prompt + [first]
    ids = torch.tensor([prefix], device=engine.device)
    mask = torch.ones_like(ids)
    base = engine.model(input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True)
    proposal = int(base.logits[0, -1].argmax())
    if proposal not in engine.inverse:
        raise ValueError("Smoke question second proposal is not a digit")
    untouched = copy.deepcopy(base.past_key_values)
    cached_evidence, replay_evidence = {}, {}
    for digit in candidates(engine.inverse[proposal]):
        print(f"HEAD candidate={digit}", flush=True)
        record = {"candidate": digit}
        report["candidate_checks"].append(record)
        cached = decoder.step(copy.deepcopy(base.past_key_values), mask, engine.ids[digit], True)
        plain = decoder.step(copy.deepcopy(base.past_key_values), mask, engine.ids[digit], False)
        assert_cache_equal(base.past_key_values, untouched)
        assert_cache_equal(cached["cache"], plain["cache"])
        if not torch.equal(cached["logits"], plain["logits"]):
            raise ValueError("Capture hooks changed cached logits")
        record["cache_isolation_and_capture_identity"] = True
        full_ids = torch.tensor([prefix + [engine.ids[digit]]], device=engine.device)
        qk = capture_all_attention_logits(
            engine.model,
            {"input_ids": full_ids, "attention_mask": torch.ones_like(full_ids)},
            tuple(decoder.sites),
        )
        full_entropy = engine.entropies([prefix + [engine.ids[digit]]], spec.entropy_layers)[0]
        compare(cached["entropy"], full_entropy, "entropy", record)
        original_scores, replay_scores = [], []
        for layer, head in (spec.lower_head, spec.higher_head):
            score = cached["scores"][layer][head]
            full_score = float(qk[layer - 1][0, head])
            compare(score, full_score, f"head_L{layer}H{head}", record)
            original_scores.append(score)
            replay_scores.append(full_score)
        cached_evidence[digit] = {"heads": original_scores, "entropy": cached["entropy"]}
        replay_evidence[digit] = {"heads": replay_scores, "entropy": full_entropy}
    decisions = []
    for evidence in (cached_evidence, replay_evidence):
        decisions.append(
            head_correction(
                engine.inverse[proposal],
                {d: e["heads"][0] for d, e in evidence.items()},
                {d: e["heads"][1] for d, e in evidence.items()},
                {d: e["entropy"] for d, e in evidence.items()},
            )
        )
    report["candidate_decisions"] = {
        "cached": decisions[0],
        "full_prefix": decisions[1],
        "match": decisions[0] == decisions[1],
    }
    if decisions[0] != decisions[1]:
        raise ValueError("Cached and full-prefix head/entropy decisions differ")


def recurrent_checks(engine, spec, question, decoder, report):
    if (
        decoder.route_layers != spec.innovation_layers
        or decoder.entropy_layers != spec.entropy_layers
    ):
        raise ValueError("Recurrent adapter layers differ from the paper profile")
    logits, cache, mask = decoder.prefill(question)
    first = int(logits.argmax())
    if first not in engine.inverse:
        raise ValueError("Smoke question did not start with a digit")
    base = decoder.step(cache, mask, first)
    proposal = int(base["logits"].argmax())
    if proposal not in engine.inverse:
        raise ValueError("Smoke question second proposal is not a digit")
    untouched = copy.deepcopy(base["cache"])
    prefix = engine.prompt(question) + [first]
    for digit in candidates(engine.inverse[proposal]):
        print(f"RECURRENT candidate={digit}", flush=True)
        record = {"candidate": digit}
        report["candidate_checks"].append(record)
        cached = decoder.step(
            copy.deepcopy(base["cache"]), base["mask"], engine.ids[digit], capture=True, audit=True
        )
        plain = decoder.step(
            copy.deepcopy(base["cache"]), base["mask"], engine.ids[digit], capture=False
        )
        assert_cache_equal(base["cache"], untouched)
        assert_cache_equal(cached["cache"], plain["cache"])
        if not torch.equal(cached["logits"], plain["logits"]):
            raise ValueError("Recurrent capture changed native logits")
        record["cache_isolation_and_capture_identity"] = True
        record["innovation_energy"] = cached["energy"]
        record["native_state_update"] = cached["innovation_audit"]
        if set(cached["innovation_audit"]) != set(spec.innovation_layers):
            raise ValueError("Native recurrent update audit did not cover all configured layers")
        for audit in cached["innovation_audit"].values():
            if not audit["state_matches"] or audit["energy_matches"] is not True:
                raise ValueError(
                    "Measured innovation is not verified by the native recurrent state update"
                )
        full_entropy = engine.entropies([prefix + [engine.ids[digit]]], spec.entropy_layers)[0]
        compare(
            [cached["entropy"][layer] for layer in spec.entropy_layers],
            full_entropy,
            "entropy",
            record,
        )


def mechanism_check(model_path, question, report):
    from .mechanism.provenance import load_config
    from .mechanism.model import Model

    config = load_config(Path(__file__).resolve().parents[2] / "configs/mechanism.json")
    model = Model(model_path, config, batch_size=1, parallel_conditions=4)
    report["mechanism_checks"] = []
    for prefix in ("2", "2456"):
        captured = model.capture([model.prompt(question, prefix)])
        replacement = model.head_replacement(captured, captured, (24, 27), "identity")
        record = {"prefix_length": len(prefix)}
        report["mechanism_checks"].append(record)
        compare(
            replacement,
            captured["head_output"][:, [24, 27]],
            "native_attention_identity",
            record,
            atol=0.025,
            rtol=0.025,
        )


@torch.inference_mode()
def smoke(model_path, model_key="qwen3_4b", report=None):
    report = {} if report is None else report
    model_path = Path(model_path)
    spec = MODELS[model_key]
    question = synthetic_question(spec.width)
    report.update(
        model_key=model_key,
        config_sha256=hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest(),
        gpu_name=torch.cuda.get_device_name(0),
        candidate_checks=[],
    )
    print("SMOKE loading " + spec.name, flush=True)
    engine = Engine(model_path)
    report["precision"] = engine.precision_receipt
    report["device_map"] = {name: str(device) for name, device in engine.device_map.items()}
    report["decoder_layers"] = len(engine.layers)
    report["model_class"] = type(engine.model).__name__
    report["weight_dtype"] = str(engine.head.weight.dtype)
    logits, hidden = engine.forward([engine.prompt(question)], [len(engine.layers)])
    compare(engine.project(hidden[len(engine.layers)]), logits, "native_final_projection", report)
    if spec.lower_head:
        decoder = HeadDecoder(engine, spec)
        head_checks(engine, spec, question, decoder, report)
        original = decoder.decode(question, False)["tokens"]
        corrected = decoder.decode(question, True)
        route, events = corrected["tokens"], corrected["events"]
    else:
        decoder = RecurrentDecoder(
            engine.model, engine.tok, {"prompt": PROMPT, "assistant_prefix": "{question} = "}
        )
        decoder.prompt_tokens = engine.prompt
        recurrent_checks(engine, spec, question, decoder, report)
        original, _ = decoder.decode(question, spec.answer_length, False)
        route, events = decoder.decode(question, spec.answer_length, True)
        if not decoder.validated:
            raise ValueError(
                "Recurrent decode did not exercise an eligible three-candidate position"
            )
    replay = decode(
        engine, question, {"length": spec.answer_length, "layers": len(engine.layers)}, "original"
    )["tokens"]
    report.update(
        original=original,
        route=route,
        greedy_full_prefix=replay,
        greedy_cache_matches_full_replay=original == replay,
        route_events=events,
    )
    if original != replay:
        raise ValueError("Cached greedy decoding differs from full-prefix greedy replay")
    del engine, decoder, logits, hidden
    gc.collect()
    torch.cuda.empty_cache()
    if model_key == "qwen3_4b":
        mechanism_check(model_path, question, report)
    return report
