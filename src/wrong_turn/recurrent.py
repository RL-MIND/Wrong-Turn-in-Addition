import torch
import copy, math


def text_config(config):
    return config.get_text_config() if hasattr(config, "get_text_config") else config


def choose_neighbor(scores, route_layers, entropy_layers):
    values = [
        float(v) for x in scores.values() for key in ("energy", "entropy") for v in x[key].values()
    ]
    if not all((math.isfinite(v) for v in values)):
        raise ValueError("Nonfinite candidate evidence")
    energies = {
        offset: sum((scores[offset]["energy"][l] for l in route_layers)) for offset in (-1, 1)
    }
    route = -1 if energies[-1] <= energies[1] else 1
    accept = all((scores[route]["entropy"][l] < scores[0]["entropy"][l] for l in entropy_layers))
    return (route if accept else 0, route)


def clone_cache(cache):
    return copy.deepcopy(cache)


def assert_cache_equal(a, b):
    import torch

    if type(a) is not type(b):
        raise RuntimeError("Cache types differ")
    if not hasattr(a, "layers"):
        if not all(hasattr(a, name) and hasattr(b, name) for name in ("key_cache", "value_cache")):
            raise RuntimeError("Unsupported cache layout for equality audit")
        for name in ("key_cache", "value_cache"):
            left, right = getattr(a, name), getattr(b, name)
            if len(left) != len(right):
                raise RuntimeError("Cache layer counts differ")
            for index, (x, y) in enumerate(zip(left, right)):
                if (
                    not isinstance(x, torch.Tensor)
                    or not isinstance(y, torch.Tensor)
                    or not torch.equal(x, y)
                ):
                    raise RuntimeError(f"Cache mismatch at layer {index}: {name}")
        if getattr(a, "_seen_tokens", None) != getattr(b, "_seen_tokens", None):
            raise RuntimeError("Cache token counts differ")
        return
    if len(a.layers) != len(b.layers):
        raise RuntimeError("Cache layer counts differ")
    for i, (x, y) in enumerate(zip(a.layers, b.layers)):
        for name in ("keys", "values", "conv_states", "recurrent_states"):
            (u, v) = (getattr(x, name, None), getattr(y, name, None))
            if u is None and v is None:
                continue
            if (
                not isinstance(u, torch.Tensor)
                or not isinstance(v, torch.Tensor)
                or (not torch.equal(u, v))
            ):
                raise RuntimeError(f"Cache mismatch at layer {i}: {name}")
        for name in ("has_previous_state", "_seen_tokens"):
            if getattr(x, name, None) != getattr(y, name, None):
                raise RuntimeError(f"Cache metadata mismatch: {i}/{name}")


def check_native_update(key, value, gain, decayed_state, next_state, clamped):
    raw = value - (decayed_state * key.unsqueeze(-1)).sum(-2)
    expected = decayed_state + key.unsqueeze(-1) * (gain * raw).unsqueeze(-2)
    if not isinstance(next_state, torch.Tensor) or next_state.shape != expected.shape:
        raise RuntimeError("Native recurrent kernel returned an unsupported state layout")
    actual = next_state.float()
    delta = ((actual - decayed_state) * key.unsqueeze(-1)).sum(-2)
    delta = delta / key.square().sum(-1, keepdim=True).clamp_min(1e-12)
    expected_innovation = raw * gain / gain.clamp_min(1e-8) if clamped else raw
    recoverable = gain >= 1e-6
    recovered = delta / gain.clamp_min(1e-8)
    expected_energy = float(expected_innovation.square().sum())
    recovered_energy = float(recovered.square().sum())
    result = {
        "state_max_abs_error": float((actual - expected).abs().max()),
        "state_matches": bool(torch.allclose(actual, expected, atol=0.005, rtol=0.01)),
        "energy_from_formula": expected_energy,
        "energy_from_native_state_update": recovered_energy,
        "energy_comparison_well_conditioned": bool(recoverable.all()),
    }
    if result["energy_comparison_well_conditioned"]:
        result["energy_matches"] = math.isclose(
            expected_energy, recovered_energy, abs_tol=1e-4, rel_tol=0.05
        )
    else:
        result["energy_matches"] = None
    return result


class InnovationCapture:

    def __init__(self, layers, route_layers, audit=False):
        self.layers = layers
        self.route_layers = route_layers
        self.original = {}
        self.energy = {}
        self.audit = audit
        self.audits = {}

    def __enter__(self):
        import torch

        try:
            for number in self.route_layers:
                module = self.layers[number - 1].linear_attn
                original = module.recurrent_gated_delta_rule
                self.original[number] = original

                def wrapper(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    initial_state,
                    output_final_state,
                    use_qk_l2norm_in_kernel=False,
                    *,
                    number=number,
                    original=original,
                ):
                    if (
                        not use_qk_l2norm_in_kernel
                        or key.shape[1] != 1
                        or value.shape[1] != 1
                        or (initial_state is None)
                    ):
                        raise RuntimeError(
                            "Expected one-token normalized recurrent decode with prefilled state"
                        )
                    k = key[:, 0]
                    k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-06)).float()
                    decay = g[:, 0].float().exp()[:, :, None, None]
                    memory = (initial_state.float() * decay * k.unsqueeze(-1)).sum(-2)
                    decayed_state = initial_state.float() * decay if self.audit else None
                    innovation = value[:, 0].float() - memory
                    if len(self.layers) == 32:
                        gain = beta[:, 0].float().unsqueeze(-1)
                        innovation = innovation * gain / gain.clamp_min(1e-08)
                    energy = innovation.square().sum()
                    if not torch.isfinite(energy):
                        raise RuntimeError("Nonfinite innovation")
                    self.energy[number] = float(energy.cpu())
                    result = original(
                        query,
                        key,
                        value,
                        g=g,
                        beta=beta,
                        initial_state=initial_state,
                        output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    )
                    if self.audit:
                        self.audits[number] = check_native_update(
                            k,
                            value[:, 0].float(),
                            beta[:, 0].float().unsqueeze(-1),
                            decayed_state,
                            result[1],
                            len(self.layers) == 32,
                        )
                    return result

                module.recurrent_gated_delta_rule = wrapper
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *unused):
        for n, fn in self.original.items():
            self.layers[n - 1].linear_attn.recurrent_gated_delta_rule = fn


class RecurrentDecoder:

    def __init__(self, model, tokenizer, prompt):
        import torch
        from .portable import text_layers, model_input_device

        self.model = model
        self.tok = tokenizer
        self.prompt = prompt
        self.device = model_input_device(model)
        (self.stack, self.layers) = text_layers(model)
        self.decoder = model.get_submodule(self.stack.rsplit(".", 1)[0])
        cfg = text_config(model.config)
        n = int(cfg.num_hidden_layers)
        self.route_layers = tuple(range(n - 3, n))
        self.entropy_layers = tuple(range(n - 2, n + 1))
        types = list(cfg.layer_types)
        if types[-1] != "full_attention" or any(
            (types[l - 1] != "linear_attention" for l in self.route_layers)
        ):
            raise RuntimeError("Unexpected hybrid architecture")
        if n not in (32, 64):
            raise RuntimeError("Only audited 32/64-layer profiles are supported")
        self.digits = []
        for d in "0123456789":
            ids = tokenizer.encode(d, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids) != d:
                raise RuntimeError("Digits must be reversible single tokens")
            self.digits.append(ids[0])
        self.inverse = {v: k for (k, v) in enumerate(self.digits)}
        self.validated = False
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.prompt_tokens = None

    def prompt_text(self, question):
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": self.prompt["prompt"].format(question=question)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return text + self.prompt["assistant_prefix"].format(question=question)

    def prefill(self, question):
        inputs = (
            self.tok(self.prompt_text(question), return_tensors="pt", add_special_tokens=False).to(
                self.device
            )
            if self.prompt_tokens is None
            else {"input_ids": torch.tensor([self.prompt_tokens(question)], device=self.device)}
        )
        if self.prompt_tokens is not None:
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        out = self.model(**inputs, use_cache=True, return_dict=True)
        if out.past_key_values is None:
            raise RuntimeError("Missing hybrid cache")
        return (out.logits[0, -1].float().cpu(), out.past_key_values, inputs["attention_mask"])

    def step(self, cache, mask, token, capture=False, audit=False):
        import torch
        from contextlib import nullcontext

        newmask = torch.cat([mask, torch.ones((1, 1), device=self.device, dtype=mask.dtype)], dim=1)
        hooks = []
        hidden = {}
        if capture:
            for n in self.entropy_layers:

                def hook(module, args, out, n=n):
                    hidden[n] = (out[0] if isinstance(out, tuple) else out)[:, -1]

                hooks.append(self.layers[n - 1].register_forward_hook(hook))
        try:
            ctx = (
                InnovationCapture(self.layers, self.route_layers, audit=audit)
                if capture
                else nullcontext()
            )
            with ctx as recorder:
                out = self.model(
                    input_ids=torch.tensor([[token]], device=self.device),
                    attention_mask=newmask,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
            logits = out.logits[0, -1].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("Nonfinite next logits")
            entropy = {}
            if capture:
                if set(recorder.energy) != set(self.route_layers):
                    raise RuntimeError("Recurrent hook was bypassed: unsupported kernel path")
                norm = self.decoder.norm
                head = self.model.get_output_embeddings()
                for n in self.entropy_layers:
                    if n == len(self.layers):
                        z = logits
                    else:
                        h = norm(hidden[n].to(next(norm.parameters()).device))
                        z = head(h.to(device=head.weight.device, dtype=head.weight.dtype))[
                            0
                        ].float()
                    lp = z.log_softmax(-1)
                    h = -(lp.exp() * lp).sum()
                    if not torch.isfinite(h):
                        raise RuntimeError("Nonfinite entropy")
                    entropy[n] = float(h.cpu())
            return dict(
                logits=logits.cpu(),
                cache=out.past_key_values,
                mask=newmask,
                energy=dict(recorder.energy) if capture else {},
                entropy=entropy,
                innovation_audit=dict(recorder.audits) if capture else {},
            )
        finally:
            for h in hooks:
                h.remove()

    def decode(self, question, answer_length, correct):
        import torch

        generated = []
        events = []
        (logits, cache, mask) = self.prefill(question)
        positions = set(range(1, answer_length - 1))
        for p in range(answer_length):
            original = int(logits.argmax())
            chosen = original
            route = 0
            offset = 0
            scores = {}
            if (
                correct
                and p in positions
                and (original in self.inverse)
                and generated
                and (generated[-1] in "0123456789")
                and (len(generated[-1]) == 1)
            ):
                d = self.inverse[original]
                outputs = {}
                audit = clone_cache(cache) if not self.validated else None
                for off in (-1, 0, 1):
                    outputs[off] = self.step(
                        clone_cache(cache), mask, self.digits[(d + off) % 10], capture=True
                    )
                    scores[off] = {k: outputs[off][k] for k in ("energy", "entropy")}
                (offset, route) = choose_neighbor(scores, self.route_layers, self.entropy_layers)
                chosen = self.digits[(d + offset) % 10]
                selected = outputs[offset]
                if not self.validated:
                    assert_cache_equal(cache, audit)
                    for off in (-1, 0, 1):
                        plain = self.step(
                            clone_cache(audit), mask, self.digits[(d + off) % 10], capture=False
                        )
                        if not torch.equal(plain["logits"], outputs[off]["logits"]):
                            raise RuntimeError("Capture-only hook changed logits")
                        assert_cache_equal(plain["cache"], outputs[off]["cache"])
                    del plain
                    print(
                        "CACHE_AUDIT passed: independent prefix clones, all three branches, plain/capture equivalence",
                        flush=True,
                    )
                    self.validated = True
                cache = selected["cache"]
                logits = selected["logits"]
                mask = selected["mask"]
                del outputs, selected, audit
            elif original not in self.eos and p < answer_length - 1:
                selected = self.step(cache, mask, chosen)
                logits = selected["logits"]
                cache = selected["cache"]
                mask = selected["mask"]
            token = self.tok.decode([chosen])
            generated.append(token)
            events.append(
                dict(
                    position=p,
                    proposal=self.tok.decode([original]),
                    chosen=token,
                    route_offset=route,
                    chosen_offset=offset,
                    digit_eligible=original in self.inverse,
                    scores=scores,
                )
            )
            if chosen in self.eos:
                generated.extend([""] * (answer_length - len(generated)))
                break
        return (generated, events)

    def process(self, row):
        import torch

        with torch.inference_mode():
            (original, _) = self.decode(row["question"], len(row["truth"]), False)
            (corrected, events) = self.decode(row["question"], len(row["truth"]), True)
        for e in events:
            e["proposal_is_gt"] = e["proposal"] == row["truth"][e["position"]]
            e["chosen_is_gt"] = e["chosen"] == row["truth"][e["position"]]
        return dict(
            row,
            original_tokens=original,
            corrected_tokens=corrected,
            original_correct=[a == b for (a, b) in zip(original, row["truth"])],
            corrected_correct=[a == b for (a, b) in zip(corrected, row["truth"])],
            events=events,
        )
