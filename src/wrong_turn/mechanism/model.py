from __future__ import annotations
import json
import torch
from ..baselines.engine import Engine
from ..baselines.prompt import apply_chat_template_compat
from ..portable import attention_sites, _apply_norm, _unpack_query_projection
from ..portable import _rope_function, _apply_rotary_position_embeddings
from .sampling import target_margin


def first(output):
    return output[0] if isinstance(output, tuple) else output


class Model:

    def __init__(self, model_path, config, batch_size=8, parallel_conditions=4):
        self.forward_batch = max(3, int(parallel_conditions)) * int(batch_size)
        self.last_control_audit = []
        self.config = config
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        torch.manual_seed(int(config["sampling_seed"]))
        loaded = Engine(model_path, attn_implementation="eager")
        self.model, self.tokenizer = loaded.model, loaded.tok
        self.layers, self.keep_kw = loaded.layers, loaded.keep_kw
        self.device = loaded.device
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.digit_ids = torch.tensor(loaded.ids, device=self.device)
        self.sites = {site.layer_zero_based: site for site in attention_sites(self.model)[1]}
        self.routing_layer = config["claim2"]["routing_layer_one_based"]
        self.site = None
        if self.routing_layer is not None:
            self.set_attention(self.routing_layer - 1)

    def set_attention(self, index):
        self.site = self.sites[index]
        self.attention = self.site.attention

    def component_module(self, index, kind):
        layer = self.layers[index]
        if kind == "mlp":
            return getattr(layer, "post_feedforward_layernorm", layer.mlp)
        if hasattr(layer, "post_feedforward_layernorm"):
            return layer.post_attention_layernorm
        return layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn

    def prompt(self, question, prefix=""):
        text = apply_chat_template_compat(
            self.tokenizer,
            [{"role": "user", "content": self.config["prompt"].format(question=question)}],
        )
        return text + self.config["assistant_prefix"].format(question=question) + prefix

    def inputs(self, prompts):
        return self.tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)

    @torch.inference_mode()
    def generate(self, questions):
        outputs = []
        start = 0
        while start < len(questions):
            count = min(self.batch_size, len(questions) - start)
            prompts = [self.prompt(q) for q in questions[start : start + count]]
            try:
                encoded = self.inputs(prompts)
                generated = self.model.generate(
                    **encoded,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.0,
                    return_dict_in_generate=False,
                    max_new_tokens=int(self.config["generation"]["max_new_tokens"]),
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.model.generation_config.eos_token_id,
                )
                width = encoded.input_ids.shape[1]
                outputs.extend(
                    self.tokenizer.batch_decode(generated[:, width:], skip_special_tokens=True)
                )
                start += count
            except torch.cuda.OutOfMemoryError:
                if count == 1:
                    raise
                self.batch_size = max(1, count // 2)
                torch.cuda.empty_cache()
        return [x.strip() for x in outputs]

    def metric(self, logits, truth, alternative=None):
        scores = logits.float()
        truth = torch.as_tensor(truth, device=scores.device, dtype=torch.long)
        digit_ids = self.digit_ids.to(scores.device)
        digits = scores[:, digit_ids]
        truth_score = digits.gather(1, truth[:, None]).squeeze(1)
        other = digits.clone()
        other.scatter_(1, truth[:, None], -torch.inf)
        logp = scores.log_softmax(-1)
        result = {
            "next_gt_margin": truth_score - other.max(1).values,
            "vocabulary_entropy": -(logp.exp() * logp).sum(1),
            "gt_top1": scores.argmax(1).eq(digit_ids[truth]).float(),
            "top_token_id": scores.argmax(1),
        }
        if alternative is not None:
            alt = torch.as_tensor(alternative, device=scores.device, dtype=torch.long)
            result["target_margin"] = target_margin(
                truth_score, digits.gather(1, alt[:, None]).squeeze(1)
            )
        return {key: value.detach().cpu().tolist() for (key, value) in result.items()}

    @torch.inference_mode()
    def capture_native(self, prompts, components=True):
        box = {"components": {}}
        handles = []

        def component_hook(key):
            def hook(module, args, output):
                box["components"][key] = first(output)[:, -1].detach().clone()
            return hook

        if components:
            for index in range(len(self.layers)):
                for kind in ("attention", "mlp"):
                    handles.append(self.component_module(index, kind).register_forward_hook(
                        component_hook((index, kind))))

        def projection(key):
            def hook(module, args, output):
                box[key] = output.detach()
            return hook

        def before(module, args, kwargs):
            box["rope"] = kwargs["position_embeddings"]
            box["mask"] = kwargs.get("attention_mask")

        def head_input(module, args):
            box["head_output"] = args[0][:, -1].detach().view(len(prompts), self.site.num_heads, -1).clone()

        if self.site is not None:
            for key in ("q", "k", "v"):
                handles.append(getattr(self.attention, key + "_proj").register_forward_hook(projection(key)))
            handles.append(self.attention.register_forward_pre_hook(before, with_kwargs=True))
            handles.append(self.attention.o_proj.register_forward_pre_hook(head_input))
        try:
            output = self.model(**self.inputs(prompts), use_cache=False, **self.keep_kw)
            box["logits"] = output.logits[:, -1].detach()
        finally:
            for handle in handles:
                handle.remove()
        if self.site is None:
            return box
        site, attn = self.site, self.attention
        b, length, _ = box["q"].shape
        q = _unpack_query_projection(box["q"], site)
        k = box["k"].view(b, length, site.num_kv_heads, site.head_dim)
        q = _apply_norm(getattr(attn, "q_norm", None), q).transpose(1, 2)
        k = _apply_norm(getattr(attn, "k_norm", None), k).transpose(1, 2)
        v = box["v"].view(b, length, site.num_kv_heads, site.head_dim).transpose(1, 2)
        q, k = _apply_rotary_position_embeddings(_rope_function(attn), q, k, *box.pop("rope"))
        box["q"] = q
        box["k"] = k.repeat_interleave(site.num_heads // site.num_kv_heads, dim=1)
        box["v"] = v.repeat_interleave(site.num_heads // site.num_kv_heads, dim=1)
        return box

    @staticmethod
    def select(captured, indices):
        return {
            key: (
                {site: value[indices] for (site, value) in data.items()}
                if key == "components"
                else (
                    data
                    if key == "mask" and data is not None and (data.shape[0] == 1)
                    else None if data is None else data[indices]
                )
            )
            for (key, data) in captured.items()
        }

    def edge_scores(self, captured, heads=None):
        heads = self.config["claim2"]["heads_zero_based"] if heads is None else heads
        return (
            (
                (captured["q"][:, heads, -1] * captured["k"][:, heads, -2]).sum(-1)
                * self.attention.scaling
            )
            .float()
            .cpu()
            .tolist()
        )

    def padded(self, prompts):
        if not prompts or len(prompts) > self.forward_batch:
            raise ValueError(f"Expected 1..{self.forward_batch} prompts, got {len(prompts)}")
        return list(prompts) + [prompts[-1]] * (self.forward_batch - len(prompts))

    @torch.inference_mode()
    def capture(self, prompts, components=True):
        return self.select(self.capture_native(self.padded(prompts), components), slice(0, len(prompts)))

    def head_replacement(self, recipient, donor, heads, mode):
        selected = list(heads)
        q = recipient["q"][:, selected, -1:].clone()
        k, v = (recipient[name][:, selected].clone() for name in ("k", "v"))
        def scores(query, key):
            z = torch.matmul(query, key.transpose(2, 3)) * self.attention.scaling
            cap = getattr(self.attention, "attn_logit_softcapping", None)
            return torch.tanh(z / cap) * cap if cap else z
        original = scores(q, k)
        if mode.startswith("Q"):
            q = donor["q"][:, selected, -1:]
        elif mode.startswith("K"):
            k[:, :, -2] = donor["k"][:, selected, -2]
        elif mode == "V":
            v[:, :, -2] = donor["v"][:, selected, -2]
        elif mode not in ("identity", "single_edge", "full_pattern"):
            raise ValueError(mode)
        logits = scores(q, k)
        if mode in ("single_edge", "full_pattern"):
            donor_logits = scores(donor["q"][:, selected, -1:], donor["k"][:, selected])
            if mode == "single_edge":
                logits[:, :, :, -2] = donor_logits[:, :, :, -2]
            else:
                logits = donor_logits
        if mode.endswith("_freeze_edge"):
            logits[:, :, :, -2] = original[:, :, :, -2]
        if recipient["mask"] is not None:
            logits = logits + recipient["mask"][:, :, -1:, :k.shape[-2]]
        weights = logits.softmax(-1, dtype=torch.float32).to(v.dtype)
        return torch.matmul(weights, v)[:, :, 0]

    @torch.inference_mode()
    def patched(self, prompts, operations, truth, alternative=None, parallel_conditions=4):
        result = []
        batch = len(prompts)
        if parallel_conditions * batch > self.forward_batch:
            raise ValueError("Intervention batch exceeds the fixed forward batch")
        control = None
        self.last_control_audit = []
        if any((op.get("qkv_component") == "K_freeze_edge" for op in operations)):
            box = self.capture(prompts, components=False)
            control = self.metric(box["logits"], truth, alternative)
        for offset in range(0, len(operations), parallel_conditions):
            group = operations[offset : offset + parallel_conditions]
            handles = []
            try:
                for i, operation in enumerate(group):
                    (start, end) = (i * batch, (i + 1) * batch)
                    layer = self.layers[operation["layer"]]
                    replacement = operation["replacement"]
                    if operation["kind"] == "heads":

                        def patch_head(
                            module,
                            args,
                            start=start,
                            end=end,
                            replacement=replacement,
                            heads=operation["heads"],
                            num_heads=self.sites[operation["layer"]].num_heads,
                        ):
                            hidden = args[0].clone()
                            view = hidden.view(hidden.shape[0], hidden.shape[1], num_heads, -1)
                            for local, head in enumerate(heads):
                                view[start:end, -1, head] = replacement[:, local].to(device=view.device, dtype=view.dtype)
                            return (view.reshape_as(hidden),) + args[1:]

                        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(patch_head))
                    else:

                        def patch_module(
                            module, args, output, start=start, end=end, replacement=replacement
                        ):
                            value = first(output).clone()
                            value[start:end, -1] = replacement.to(device=value.device, dtype=value.dtype)
                            return (value,) + output[1:] if isinstance(output, tuple) else value

                        module = self.component_module(operation["layer"], operation["kind"])
                        handles.append(module.register_forward_hook(patch_module))
                output = self.model(
                    **self.inputs(self.padded(prompts * len(group))),
                    use_cache=False,
                    **self.keep_kw,
                )
                for i, operation in enumerate(group):
                    metric = self.metric(
                        output.logits[i * batch : (i + 1) * batch, -1], truth, alternative
                    )
                    result.append((operation, metric))
                    if operation.get("qkv_component") == "K_freeze_edge":
                        report = {
                            "condition": operation["name"],
                            "fixed_batch": self.forward_batch,
                            "dtype": str(output.logits.dtype),
                        }
                        for name in ("next_gt_margin", "vocabulary_entropy"):
                            report[name + "_abs_errors"] = [
                                abs(a - b) for (a, b) in zip(metric[name], control[name])
                            ]
                        self.last_control_audit.append(report)
                        print("K_FREEZE_AUDIT " + json.dumps(report), flush=True)
                        if any(
                            (
                                value > 0.05
                                for name in ("next_gt_margin", "vocabulary_entropy")
                                for value in report[name + "_abs_errors"]
                            )
                        ):
                            raise RuntimeError(
                                "K freeze failed the same-shape baseline check; see K_FREEZE_AUDIT"
                            )
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    "Fixed-shape measurement batch ran out of memory. No samples were skipped. Use a smaller source batch in a NEW measurement output directory."
                ) from exc
            finally:
                for handle in handles:
                    handle.remove()
        return result
