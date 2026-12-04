from __future__ import annotations
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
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
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype="auto",
            attn_implementation="eager",
            device_map={"": "cuda:0"},
        ).eval()
        for key, expected in config["architecture"].items():
            if getattr(self.model.config, key) != expected:
                raise ValueError(f"Architecture mismatch at {key}: expected {expected}")
        self.device = self.model.device
        ids = [self.tokenizer.encode(str(d), add_special_tokens=False) for d in range(10)]
        if any((len(x) != 1 or self.tokenizer.decode(x) != str(d) for (d, x) in enumerate(ids))):
            raise ValueError("Digits must be reversible single tokens")
        self.digit_ids = torch.tensor([x[0] for x in ids], device=self.device)
        self.attention = self.model.model.layers[33].self_attn
        self.audited = False
        self.capture(
            [self.prompt("9713138890 + 5336394197 + 9510206902", "2456")], components=False
        )

    def prompt(self, question, prefix=""):
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": self.config["prompt"].format(question=question)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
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
        truth = torch.as_tensor(truth, device=self.device, dtype=torch.long)
        digits = scores[:, self.digit_ids]
        truth_score = digits.gather(1, truth[:, None]).squeeze(1)
        other = digits.clone()
        other.scatter_(1, truth[:, None], -torch.inf)
        logp = scores.log_softmax(-1)
        result = {
            "next_gt_margin": truth_score - other.max(1).values,
            "vocabulary_entropy": -(logp.exp() * logp).sum(1),
            "gt_top1": scores.argmax(1).eq(self.digit_ids[truth]).float(),
            "top_token_id": scores.argmax(1),
        }
        if alternative is not None:
            alt = torch.as_tensor(alternative, device=self.device, dtype=torch.long)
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
            for index, layer in enumerate(self.model.model.layers):
                for kind, attr in (("attention", "self_attn"), ("mlp", "mlp")):
                    handles.append(
                        getattr(layer, attr).register_forward_hook(component_hook((index, kind)))
                    )

        def projection(key):

            def hook(module, args, output):
                box[key] = output.detach()

            return hook

        for key in ("q", "k", "v"):
            handles.append(
                getattr(self.attention, key + "_proj").register_forward_hook(projection(key))
            )

        def before(module, args, kwargs):
            box["rope"] = kwargs["position_embeddings"]
            box["mask"] = kwargs.get("attention_mask")

        def head_input(module, args):
            box["head_output"] = args[0][:, -1].detach().view(len(prompts), 32, -1).clone()

        handles.append(self.attention.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(self.attention.o_proj.register_forward_pre_hook(head_input))
        try:
            output = self.model(**self.inputs(prompts), use_cache=False, logits_to_keep=1)
            box["logits"] = output.logits[:, -1].detach()
        finally:
            for handle in handles:
                handle.remove()
        (b, length, _) = box["q"].shape
        attn = self.attention
        q = attn.q_norm(box["q"].view(b, length, -1, attn.head_dim)).transpose(1, 2)
        k = attn.k_norm(box["k"].view(b, length, -1, attn.head_dim)).transpose(1, 2)
        v = box["v"].view(b, length, -1, attn.head_dim).transpose(1, 2)
        (q, k) = apply_rotary_pos_emb(q, k, *box.pop("rope"))
        box["q"] = q
        box["k"] = repeat_kv(k, attn.num_key_value_groups)
        box["v"] = repeat_kv(v, attn.num_key_value_groups)
        if not self.audited:
            recomputed = self.head_replacement(box, box, tuple(range(32)), "identity")
            tolerance = 0.025 if recomputed.dtype == torch.bfloat16 else 0.004
            if not torch.allclose(recomputed, box["head_output"], atol=tolerance, rtol=tolerance):
                err = float((recomputed - box["head_output"]).abs().max())
                raise RuntimeError(
                    f"Attention reconstruction does not match model o_proj input: {err}"
                )
            self.audited = True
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

    def edge_scores(self, captured, heads=(24, 27)):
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
        padded = self.padded(prompts)
        box = self.capture_native(padded, components=components)
        reconstructed = self.head_replacement(box, box, tuple(range(32)), "identity")
        actual = box["head_output"]
        geometry = (len(prompts), int(box["q"].shape[-2]), str(actual.dtype))
        seen = getattr(self, "_audited_geometries", set())
        if geometry not in seen:
            print(
                "ATTENTION_RECON_AUDIT "
                + json.dumps(
                    {
                        "real_batch": len(prompts),
                        "fixed_batch": self.forward_batch,
                        "tokens": geometry[1],
                        "dtype": geometry[2],
                        "native_shape_max_abs_error": float(
                            (reconstructed.float() - actual.float()).abs().max()
                        ),
                    }
                ),
                flush=True,
            )
            seen.add(geometry)
            self._audited_geometries = seen
        tolerance = 0.025 if actual.dtype == torch.bfloat16 else 0.004
        if not torch.allclose(reconstructed, actual, atol=tolerance, rtol=tolerance):
            raise RuntimeError(
                "Native-shape attention reconstruction failed: "
                + json.dumps(
                    {
                        "max_abs_error": float(
                            (reconstructed.float() - actual.float()).abs().max()
                        ),
                        "dtype": str(actual.dtype),
                        "shape": list(actual.shape),
                    }
                )
            )
        return self.select(box, slice(0, len(prompts)))

    def head_replacement(self, recipient, donor, heads, mode):
        selected = list(heads)
        (q, k, v) = (recipient[name].clone() for name in ("q", "k", "v"))
        original = torch.matmul(q, k.transpose(2, 3)) * self.attention.scaling
        if mode.startswith("Q"):
            q[:, selected, -1] = donor["q"][:, selected, -1]
        elif mode.startswith("K"):
            k[:, selected, -2] = donor["k"][:, selected, -2]
        elif mode == "V":
            v[:, selected, -2] = donor["v"][:, selected, -2]
        elif mode not in ("identity", "single_edge", "full_pattern"):
            raise ValueError(mode)
        logits = torch.matmul(q, k.transpose(2, 3)) * self.attention.scaling
        if mode in ("single_edge", "full_pattern"):
            donor_logits = (
                torch.matmul(donor["q"], donor["k"].transpose(2, 3)) * self.attention.scaling
            )
            if mode == "single_edge":
                logits[:, selected, -1, -2] = donor_logits[:, selected, -1, -2]
            else:
                logits[:, selected, -1] = donor_logits[:, selected, -1]
        if mode.endswith("_freeze_edge"):
            logits[:, selected, -1, -2] = original[:, selected, -1, -2]
        if mode == "K_freeze_edge":
            if not torch.equal(logits[:, :, -1], original[:, :, -1]) or not torch.equal(
                v, recipient["v"]
            ):
                error = float((logits[:, :, -1].float() - original[:, :, -1].float()).abs().max())
                raise RuntimeError(
                    f"K freeze changed another last-query logit or V: max_logit_error={error}"
                )
        if recipient["mask"] is not None:
            logits = logits + recipient["mask"][:, :, :, : k.shape[-2]]
        weights = logits.softmax(-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(weights, v)[:, selected, -1]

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
                    layer = self.model.model.layers[operation["layer"]]
                    replacement = operation["replacement"]
                    if operation["kind"] == "heads":

                        def patch_head(
                            module,
                            args,
                            start=start,
                            end=end,
                            replacement=replacement,
                            heads=operation["heads"],
                        ):
                            hidden = args[0].clone()
                            view = hidden.view(hidden.shape[0], hidden.shape[1], 32, -1)
                            for local, head in enumerate(heads):
                                view[start:end, -1, head] = replacement[:, local].to(view.dtype)
                            return (view.reshape_as(hidden),) + args[1:]

                        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(patch_head))
                    else:

                        def patch_module(
                            module, args, output, start=start, end=end, replacement=replacement
                        ):
                            value = first(output).clone()
                            value[start:end, -1] = replacement.to(value.dtype)
                            return (value,) + output[1:] if isinstance(output, tuple) else value

                        attr = "self_attn" if operation["kind"] == "attention" else "mlp"
                        handles.append(getattr(layer, attr).register_forward_hook(patch_module))
                output = self.model(
                    **self.inputs(self.padded(prompts * len(group))),
                    use_cache=False,
                    logits_to_keep=1,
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
