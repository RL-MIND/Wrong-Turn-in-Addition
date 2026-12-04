import copy
import traceback
import torch
from .protocol import MODELS, candidates, head_correction
from .recurrent import assert_cache_equal
from .routing import HeadDecoder


def difference(left, right, atol=0.05, rtol=0.01):
    left = torch.as_tensor(left).detach().float().cpu()
    right = torch.as_tensor(right).detach().float().cpu()
    if left.shape != right.shape:
        raise ValueError("Diagnostic tensor shapes differ")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Nonfinite diagnostic tensor")
    delta = left - right
    return {
        "max_abs_error": float(delta.abs().max()),
        "relative_l2_error": float(delta.norm() / right.norm().clamp_min(1e-12)),
        "atol": atol,
        "rtol": rtol,
        "passed": bool(torch.allclose(left, right, atol=atol, rtol=rtol)),
        "exact": bool(torch.equal(left, right)),
    }


def native_entropy(engine, output, layers):
    states = output.hidden_states
    if states is None or len(states) != len(engine.layers) + 1:
        raise ValueError("Native hidden-state tuple does not cover the text decoder")
    values = []
    for layer in layers:
        logits = (
            output.logits[:, -1].float()
            if layer == len(engine.layers)
            else engine.project(states[layer][:, -1])
        )
        lp = logits.log_softmax(-1)
        values.append(float(-(lp.exp() * lp).sum()))
    return values


def decision(proposal, evidence):
    return head_correction(
        proposal,
        {d: e["heads"][0] for d, e in evidence.items()},
        {d: e["heads"][1] for d, e in evidence.items()},
        {d: e["entropy"] for d, e in evidence.items()},
    )


def backend_state(engine):
    return {
        name or "<root>": str(config._attn_implementation)
        for name, module in engine.model.named_modules()
        if (config := getattr(module, "config", None)) is not None
        and hasattr(config, "_attn_implementation")
    }


def switch_attention(engine, backend, record):
    record["backend_before_switch"] = backend_state(engine)
    try:
        engine.model.set_attn_implementation(backend)
    finally:
        record["backend_after_switch"] = backend_state(engine)
    actual = {}
    for index, layer in enumerate(engine.layers, 1):
        attention = getattr(layer, "self_attn", None)
        config = getattr(attention, "config", None)
        actual[index] = getattr(config, "_attn_implementation", None)
    record["text_attention_backends"] = actual
    if not actual or any(value != backend for value in actual.values()):
        raise ValueError(f"Loaded text attention modules did not all switch to {backend}: {actual}")


@torch.inference_mode()
def native_greedy(engine, question, length):
    ids = torch.tensor([engine.prompt(question)], device=engine.device)
    mask = torch.ones_like(ids)
    output = engine.model(input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True)
    tokens = []
    for position in range(length):
        token = int(output.logits[0, -1].argmax())
        tokens.append(engine.tok.decode([token]))
        if token in engine.eos:
            tokens.extend([""] * (length - len(tokens)))
            break
        if position < length - 1:
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            output = engine.model(
                input_ids=torch.tensor([[token]], device=engine.device),
                attention_mask=mask,
                past_key_values=output.past_key_values,
                use_cache=True,
                return_dict=True,
            )
    return tokens


def generation_checks(engine, spec, question, report):
    from .baselines.evaluate import decode

    decoder = HeadDecoder(engine, spec)
    checks = report["generation_checks"] = {}
    operations = {
        "adapter_greedy": lambda: decoder.decode(question, False),
        "native_greedy": lambda: {"tokens": native_greedy(engine, question, spec.answer_length)},
        "full_prefix_greedy": lambda: decode(
            engine,
            question,
            {"length": spec.answer_length, "layers": len(engine.layers)},
            "original",
        ),
        "adapter_corrected": lambda: decoder.decode(question, True),
    }
    for name, operation in operations.items():
        print("DIAGNOSE generation=" + name, flush=True)
        try:
            checks[name] = {"status": "recorded", **operation()}
        except Exception:
            checks[name] = {"status": "failed", "error": traceback.format_exc()}
    for name in ("native_greedy", "full_prefix_greedy"):
        if all(checks[k]["status"] == "recorded" for k in ("adapter_greedy", name)):
            checks["adapter_matches_" + name] = (
                checks["adapter_greedy"]["tokens"] == checks[name]["tokens"]
            )
    checks["complete"] = all(checks[name]["status"] == "recorded" for name in operations)
    return checks["complete"]


@torch.inference_mode()
def inspect_variant(engine, spec, prefix, proposal, record):
    from .portable import capture_all_attention_logits

    decoder = HeadDecoder(engine, spec)
    ids = torch.tensor([prefix], device=engine.device)
    mask = torch.ones_like(ids)
    base = engine.model(
        input_ids=ids, attention_mask=mask, use_cache=True, return_dict=True, **engine.keep_kw
    )
    untouched = copy.deepcopy(base.past_key_values)
    record.update(
        backend=backend_state(engine),
        prefix_proposal_id=int(base.logits[0, -1].argmax()),
        candidate_checks=[],
    )
    cached_evidence, full_evidence = {}, {}
    for digit in candidates(proposal):
        item = {"candidate": digit}
        record["candidate_checks"].append(item)
        print(f"DIAGNOSE candidate={digit}", flush=True)
        try:
            token = engine.ids[digit]
            cached = decoder.step(copy.deepcopy(base.past_key_values), mask, token, True)
            new_mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            native = engine.model(
                input_ids=torch.tensor([[token]], device=engine.device),
                attention_mask=new_mask,
                past_key_values=copy.deepcopy(base.past_key_values),
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
                **engine.keep_kw,
            )
            assert_cache_equal(base.past_key_values, untouched)
            assert_cache_equal(cached["cache"], native.past_key_values)
            item["independent_cache_identity"] = True
            native_values = native_entropy(engine, native, spec.entropy_layers)
            item["adapter_native_logits"] = difference(
                cached["logits"], native.logits[:, -1], atol=0, rtol=0
            )
            item["adapter_native_entropy"] = difference(
                cached["entropy"], native_values, atol=1e-6, rtol=1e-6
            )
            full_ids = torch.tensor([prefix + [token]], device=engine.device)
            full = engine.model(
                input_ids=full_ids,
                attention_mask=torch.ones_like(full_ids),
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
                **engine.keep_kw,
            )
            full_values = native_entropy(engine, full, spec.entropy_layers)
            original_full = engine.entropies([prefix + [token]], spec.entropy_layers)[0]
            item["entropy_layers"] = list(spec.entropy_layers)
            item["entropy_values"] = {
                "adapter_cached": cached["entropy"],
                "native_cached": native_values,
                "native_full_prefix": full_values,
                "adapter_full_prefix": original_full,
            }
            item["full_adapter_native_entropy"] = difference(
                original_full, full_values, atol=1e-6, rtol=1e-6
            )
            item["original_entropy_gate"] = difference(cached["entropy"], original_full)
            item["native_cached_full_logits"] = difference(native.logits[:, -1], full.logits[:, -1])
            item["next_token_ids"] = {
                "cached": int(native.logits[0, -1].argmax()),
                "full_prefix": int(full.logits[0, -1].argmax()),
            }
            item["hidden_state_trace"] = [
                {
                    "index": index,
                    "kind": "final_normalized" if index == len(engine.layers) else "block_input",
                    **difference(a[:, -1], b[:, -1]),
                }
                for index, (a, b) in enumerate(zip(native.hidden_states, full.hidden_states))
            ]
            qk = capture_all_attention_logits(
                engine.model,
                {"input_ids": full_ids, "attention_mask": torch.ones_like(full_ids)},
                tuple(decoder.sites),
            )
            cached_scores, full_scores = [], []
            item["heads"] = []
            for layer, head in (spec.lower_head, spec.higher_head):
                own = cached["scores"][layer][head]
                replay = float(qk[layer - 1][0, head])
                item["heads"].append(
                    {
                        "layer": layer,
                        "head": head,
                        "cached": own,
                        "full_prefix": replay,
                        **difference(own, replay),
                    }
                )
                cached_scores.append(own)
                full_scores.append(replay)
            cached_evidence[digit] = {"heads": cached_scores, "entropy": cached["entropy"]}
            full_evidence[digit] = {"heads": full_scores, "entropy": original_full}
            item["status"] = "recorded"
            del cached, native, full, qk
        except Exception:
            item.update(status="failed", error=traceback.format_exc())
    if len(cached_evidence) == 3 and len(full_evidence) == 3:
        cached_decision = decision(proposal, cached_evidence)
        full_decision = decision(proposal, full_evidence)
        record["decisions"] = {
            "cached": cached_decision,
            "full_prefix": full_decision,
            "match": cached_decision == full_decision,
        }
    record["complete"] = all(x.get("status") == "recorded" for x in record["candidate_checks"])


@torch.inference_mode()
def diagnose(model_path, model_key, report):
    from .baselines.engine import Engine
    from .validation import synthetic_question

    spec = MODELS[model_key]
    if not spec.lower_head:
        raise ValueError("Cache diagnostics require an attention-head profile")
    engine = Engine(model_path)
    report.update(
        precision=engine.precision_receipt,
        device_map={name: str(device) for name, device in engine.device_map.items()},
        parameter_bytes_by_device={},
        model_class=type(engine.model).__name__,
        weight_dtype=str(engine.head.weight.dtype),
        variants={},
        release_validation="unresolved; diagnostics do not replace the original smoke gates",
    )
    for parameter in engine.model.parameters():
        device = str(parameter.device)
        sizes = report["parameter_bytes_by_device"]
        sizes[device] = sizes.get(device, 0) + parameter.numel() * parameter.element_size()
    question = synthetic_question(spec.width)
    prompt = engine.prompt(question)
    ids = torch.tensor([prompt], device=engine.device)
    initial = engine.model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        return_dict=True,
        **engine.keep_kw,
    )
    first = int(initial.logits[0, -1].argmax())
    if first not in engine.inverse:
        raise ValueError("Diagnostic question did not start with a digit")
    prefix = prompt + [first]
    ids = torch.tensor([prefix], device=engine.device)
    base = engine.model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=True,
        return_dict=True,
        **engine.keep_kw,
    )
    token = int(base.logits[0, -1].argmax())
    if token not in engine.inverse:
        raise ValueError("Diagnostic second proposal is not a digit")
    proposal = engine.inverse[token]
    report.update(question=question, prefix_ids=prefix, proposal=proposal)
    del initial, base
    for name in ("checkpoint_backend", "eager_backend"):
        record = {}
        report["variants"][name] = record
        try:
            if name == "eager_backend":
                switch_attention(engine, "eager", record)
            inspect_variant(engine, spec, prefix, proposal, record)
            if name == "checkpoint_backend":
                generation_complete = generation_checks(engine, spec, question, record)
                record["complete"] = record["complete"] and generation_complete
        except Exception:
            record.update(complete=False, error=traceback.format_exc())
    if not all(v.get("complete") for v in report["variants"].values()):
        raise ValueError("At least one diagnostic variant is incomplete; inspect retained evidence")
    return report
