import importlib.util
import inspect
import sys
from pathlib import Path
import torch
import transformers
from .common import PROMPT


class Engine:

    def __init__(self, path, reserve=6, attn_implementation=None):
        from accelerate import init_empty_weights, infer_auto_device_map

        config = transformers.AutoConfig.from_pretrained(
            path, local_files_only=True, trust_remote_code=True
        )
        self.cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        loader = None
        for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            cls = getattr(transformers, name, None)
            if cls is not None and type(config) in cls._model_mapping:
                loader = cls
                break
        if loader is None:
            raise RuntimeError(f"Transformers does not support {type(config).__name__}")
        from .precision import checkpoint_precision

        dtype_name, self.precision_receipt = checkpoint_precision(path)
        dtype = getattr(torch, dtype_name)
        print("CHECKPOINT_PRECISION", self.precision_receipt, flush=True)
        key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        budgets = {}
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                (free, _) = torch.cuda.mem_get_info()
            budgets[i] = max(0, int(min(free * 0.9, free - reserve * 2**30)))
        with init_empty_weights():
            skeleton = loader.from_config(config, **{key: dtype})
            skeleton.tie_weights()
        mapping = infer_auto_device_map(
            skeleton,
            max_memory={**budgets, "cpu": 0},
            no_split_module_classes=skeleton._no_split_modules,
            dtype=dtype,
        )
        if any((str(v) in ("cpu", "disk", "meta") for v in mapping.values())):
            raise RuntimeError(f"Available GPU memory is insufficient: {budgets}")
        self.device_map = dict(mapping)
        del skeleton
        self.model = (
            loader.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=True,
                device_map=mapping,
                **({"attn_implementation": attn_implementation} if attn_implementation else {}),
                **{key: dtype},
            )
            .eval()
            .requires_grad_(False)
        )
        self.tok = transformers.AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=True, use_fast=True
        )
        self.device = self.model.get_input_embeddings().weight.device
        self.layers = None
        for name in (
            "model.layers",
            "model.language_model.layers",
            "language_model.layers",
            "model.language_model.model.layers",
            "language_model.model.layers",
        ):
            try:
                layers = self.model.get_submodule(name)
            except AttributeError:
                continue
            if isinstance(layers, torch.nn.ModuleList):
                self.layers = layers
                self.norm = self.model.get_submodule(name.rsplit(".", 1)[0]).norm
                break
        if self.layers is None:
            raise RuntimeError("Text decoder stack not found")
        self.head = self.model.get_output_embeddings()
        self.ids = [self.tok.encode(str(d), add_special_tokens=False) for d in range(10)]
        if any((len(x) != 1 for x in self.ids)):
            raise ValueError("Digits must be single tokens")
        self.ids = [x[0] for x in self.ids]
        if any((self.tok.decode([t]) != str(i) for (i, t) in enumerate(self.ids))):
            raise ValueError("Digit tokenizer round-trip failed")
        self.inverse = {t: i for (i, t) in enumerate(self.ids)}
        from .prompt import apply_chat_template_compat

        self.render = apply_chat_template_compat
        params = inspect.signature(self.model.forward).parameters
        self.keep_kw = (
            {"logits_to_keep": 1}
            if "logits_to_keep" in params
            else {"num_logits_to_keep": 1} if "num_logits_to_keep" in params else {}
        )
        self.eos = self.model.generation_config.eos_token_id
        if self.eos is None:
            self.eos = self.tok.eos_token_id
        self.eos = set(self.eos if isinstance(self.eos, list) else [self.eos])
        print(
            "MODEL_READY",
            type(self.model).__name__,
            "layers",
            len(self.layers),
            "device_map",
            getattr(self.model, "hf_device_map", mapping),
            flush=True,
        )

    def prompt(self, question):
        text = self.render(
            self.tok, [{"role": "user", "content": PROMPT.format(question=question)}]
        )
        return (
            self.tok([text + question + " = "], add_special_tokens=False, return_tensors="pt")
            .input_ids[0]
            .tolist()
        )

    @torch.no_grad()
    def normalized(self, state):
        weight = self.norm.weight
        return self.norm(state.to(device=weight.device, dtype=weight.dtype))

    @torch.no_grad()
    def project(self, raw):
        h = self.normalized(raw).to(device=self.head.weight.device, dtype=self.head.weight.dtype)
        logits = self.head(h).float()
        cap = getattr(self.cfg, "final_logit_softcapping", None)
        return torch.tanh(logits / cap) * cap if cap else logits

    @torch.no_grad()
    def forward(self, sequences, capture=(), steering=None):
        if len({len(s) for s in sequences}) != 1:
            raise ValueError("Candidate batches must share sequence length")
        (states, handles) = ({}, [])
        if steering is not None:
            (alpha, probe) = steering

            def intervene(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                j = probe(h[:, -1].float().to(next(probe.parameters()).device)).argmax(-1)
                delta = probe.weight[j].to(h.device, h.dtype) * alpha
                edited = h.clone()
                edited[:, -1] += delta
                return (edited, *output[1:]) if isinstance(output, tuple) else edited

            handles.append(self.layers[-1].register_forward_hook(intervene))
        for number in capture:

            def hook(module, args, out, n=number):
                states[n] = (out[0] if isinstance(out, tuple) else out)[:, -1].detach()

            handles.append(self.layers[number - 1].register_forward_hook(hook))
        ids = torch.tensor(sequences, device=self.device)
        try:
            output = self.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                return_dict=True,
                **self.keep_kw,
            )
            z = output.logits[:, -1].float()
            if not torch.isfinite(z).all():
                raise RuntimeError("Nonfinite model logits")
            return (z, states)
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def entropies(self, sequences, layers):
        (z, states) = self.forward(sequences, layers)
        values = []
        for n in layers:
            logits = z if n == len(self.layers) else self.project(states[n])
            lp = logits.log_softmax(-1)
            values.append((-(lp.exp() * lp).sum(-1)).cpu())
        return torch.stack(values, dim=1).tolist()

    @torch.no_grad()
    def normalized_cpu(self, array):
        import numpy as np

        out = np.empty_like(array, dtype=np.float32)
        for i in range(0, len(array), 512):
            out[i : i + 512] = (
                self.normalized(torch.from_numpy(array[i : i + 512])).float().cpu().numpy()
            )
        return out
