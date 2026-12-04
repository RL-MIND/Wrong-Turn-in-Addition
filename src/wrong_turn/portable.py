from __future__ import annotations
import importlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _load_with(loader, model_path: Path, device: str, device_map: str | None):
    placement = device_map if device_map else {"": device}
    kwargs = {"local_files_only": True, "trust_remote_code": True, "device_map": placement}
    major = int(transformers.__version__.split(".", 1)[0])
    kwargs["dtype" if major >= 5 else "torch_dtype"] = "auto"
    return loader.from_pretrained(model_path, **kwargs).eval()


def load_text_model(model_path: Path, device: str, device_map: str | None = None):
    try:
        config = AutoConfig.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True
        )
    except (KeyError, ValueError) as error:
        raw_config_path = model_path / "config.json"
        raw_config = (
            json.loads(raw_config_path.read_text(encoding="utf-8"))
            if raw_config_path.is_file()
            else {}
        )
        raise RuntimeError(
            f"Installed Transformers cannot construct this local checkpoint: model_type={raw_config.get('model_type', 'unknown')}, transformers={transformers.__version__}. Use an environment whose Transformers build explicitly supports that model type; do not mix environments inside one run root."
        ) from error
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, use_fast=True, trust_remote_code=True
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    attempts = [("AutoModelForCausalLM", AutoModelForCausalLM)]
    for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
        loader = getattr(transformers, name, None)
        if loader is not None:
            attempts.append((name, loader))
    failures = []
    for name, loader in attempts:
        try:
            model = _load_with(loader, model_path, device, device_map)
            assert_cuda_only_placement(model)
            return (tokenizer, model, config, name)
        except (ImportError, KeyError, TypeError, ValueError, OSError) as error:
            failures.append(f"{name}: {type(error).__name__}: {error}")
    raise RuntimeError(
        f"No installed Transformers auto class can load this checkpoint. model_type={getattr(config, 'model_type', 'unknown')}; "
        + " | ".join(failures)
    )


def assert_cuda_only_placement(model) -> None:
    device_map = getattr(model, "hf_device_map", None)
    if not device_map:
        return
    forbidden = {}
    for module, placement in device_map.items():
        normalized = str(placement).lower()
        if normalized in {"cpu", "disk", "meta"}:
            forbidden[str(module)] = str(placement)
    if forbidden:
        preview = dict(list(forbidden.items())[:12])
        raise RuntimeError(
            f"Automatic placement used CPU/disk/meta offload, which is forbidden for reproducible GPU scans: {preview}"
        )


def model_input_device(model) -> torch.device:
    embeddings = model.get_input_embeddings()
    weight = getattr(embeddings, "weight", None)
    if weight is None:
        raise RuntimeError("Loaded model does not expose text input embeddings")
    return weight.device


def _candidate_layer_stacks(model):
    paths = (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "text_model", "layers"),
        ("model", "text_model", "model", "layers"),
    )
    for path in paths:
        value = model
        try:
            for piece in path:
                value = getattr(value, piece)
        except AttributeError:
            continue
        if isinstance(value, torch.nn.ModuleList) and len(value):
            yield (".".join(path), value)


def text_layers(model):
    candidates = list(_candidate_layer_stacks(model))
    if not candidates:
        raise RuntimeError("Could not locate the decoder text-layer ModuleList")
    ranked = sorted(
        candidates,
        key=lambda item: (
            sum(
                (
                    int(
                        hasattr(layer, "self_attn")
                        or hasattr(layer, "attention")
                        or hasattr(layer, "linear_attn")
                    )
                    for layer in item[1]
                )
            ),
            len(item[1]),
        ),
        reverse=True,
    )
    return ranked[0]


@dataclass(frozen=True)
class AttentionSite:
    layer_zero_based: int
    module_path: str
    attention: torch.nn.Module
    num_heads: int
    num_kv_heads: int
    head_dim: int
    q_projection_width: int
    k_projection_width: int
    q_projection_layout: str
    attention_kind: str


def _first_int(owner, *names: str) -> int | None:
    for name in names:
        value = getattr(owner, name, None)
        if value is not None:
            return int(value)
    return None


def attention_sites(model) -> tuple[str, tuple[AttentionSite, ...]]:
    (stack_path, layers) = text_layers(model)
    sites = []
    for index, layer in enumerate(layers):
        found = None
        for name in ("self_attn", "attention"):
            module = getattr(layer, name, None)
            if module is not None and hasattr(module, "q_proj") and hasattr(module, "k_proj"):
                found = (name, module)
                break
        if found is None:
            continue
        (name, attention) = found
        config = getattr(attention, "config", getattr(model, "config", None))
        heads = _first_int(attention, "num_heads") or _first_int(
            config, "num_attention_heads", "n_head"
        )
        kv_heads = (
            _first_int(attention, "num_key_value_heads")
            or _first_int(config, "num_key_value_heads")
            or heads
        )
        head_dim = _first_int(attention, "head_dim")
        if head_dim is None and kv_heads:
            k_width = int(attention.k_proj.out_features)
            if k_width % kv_heads:
                raise RuntimeError(f"Layer {index}: k_proj width is not divisible by KV heads")
            head_dim = k_width // kv_heads
        if not heads or not kv_heads or (not head_dim) or heads % kv_heads:
            raise RuntimeError(f"Layer {index}: incomplete Q/K head topology")
        q_width = int(attention.q_proj.out_features)
        k_width = int(attention.k_proj.out_features)
        expected_q_width = heads * head_dim
        expected_k_width = kv_heads * head_dim
        if k_width != expected_k_width:
            raise RuntimeError(
                f"Layer {index}: k_proj width {k_width} does not match {kv_heads} KV heads x {head_dim} dimensions"
            )
        if q_width == expected_q_width:
            q_layout = "query_only"
        elif q_width == 2 * expected_q_width:
            output_projection = getattr(attention, "o_proj", None)
            output_width = getattr(output_projection, "in_features", None)
            if output_width != expected_q_width:
                raise RuntimeError(
                    f"Layer {index}: doubled q_proj width has no matching per-head query/output-gate topology"
                )
            q_layout = "per_head_query_output_gate"
        else:
            raise RuntimeError(
                f"Layer {index}: unsupported q_proj width {q_width}; expected {expected_q_width} (query only) or {2 * expected_q_width} (per-head query/output gate)"
            )
        layer_types = getattr(config, "layer_types", None)
        kind = (
            str(layer_types[index])
            if isinstance(layer_types, (list, tuple)) and index < len(layer_types)
            else attention.__class__.__name__
        )
        sites.append(
            AttentionSite(
                layer_zero_based=index,
                module_path=f"{stack_path}.{index}.{name}",
                attention=attention,
                num_heads=heads,
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                q_projection_width=q_width,
                k_projection_width=k_width,
                q_projection_layout=q_layout,
                attention_kind=kind,
            )
        )
    if not sites:
        raise RuntimeError("No standard multi-head Q/K attention layers were found")
    return (stack_path, tuple(sites))


def render_arithmetic_prompt(tokenizer, question: str, prefix: str = "") -> str:
    messages = [{"role": "user", "content": f"Calculate {question}. Only output a number."}]
    kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    try:
        text = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        text = tokenizer.apply_chat_template(messages, **kwargs)
    return text + question + " = " + prefix


def _slice_sequence(value: torch.Tensor, count: int = 2) -> torch.Tensor:
    if value.ndim < 2:
        raise RuntimeError(f"Position embedding has unexpected shape {tuple(value.shape)}")
    return value[..., -count:, :].detach()


def _apply_norm(module, value: torch.Tensor) -> torch.Tensor:
    return module(value) if module is not None else value


def _unpack_query_projection(value: torch.Tensor, site: AttentionSite) -> torch.Tensor:
    (batch, sequence, width) = value.shape
    if width != site.q_projection_width:
        raise RuntimeError(
            f"Layer {site.layer_zero_based}: captured q width {width} changed from audited width {site.q_projection_width}"
        )
    if site.q_projection_layout == "query_only":
        return value.reshape(batch, sequence, site.num_heads, site.head_dim)
    if site.q_projection_layout == "per_head_query_output_gate":
        packed = value.reshape(batch, sequence, site.num_heads, 2 * site.head_dim)
        (query, _output_gate) = packed.chunk(2, dim=-1)
        return query
    raise RuntimeError(
        f"Layer {site.layer_zero_based}: unsupported audited q layout {site.q_projection_layout}"
    )


def _rope_function(attention):
    module = importlib.import_module(attention.__class__.__module__)
    function = getattr(module, "apply_rotary_pos_emb", None)
    if function is None:
        raise RuntimeError(
            f"{attention.__class__.__name__} exposes Q/K projections but its modeling module has no apply_rotary_pos_emb"
        )
    return function


def _rope_call_layout(function) -> str:
    parameters = [
        parameter
        for parameter in inspect.signature(function).parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    names = [parameter.name.lower() for parameter in parameters]
    if len(names) >= 3 and names[1:3] == ["cos", "sin"]:
        return "single_tensor"
    if len(names) >= 4 and names[2:4] == ["cos", "sin"]:
        return "paired_qk"
    raise RuntimeError(
        f"Unsupported apply_rotary_pos_emb convention: signature={inspect.signature(function)}"
    )


def _apply_rotary_position_embeddings(function, q, k, cos, sin):
    layout = _rope_call_layout(function)
    try:
        if layout == "single_tensor":
            rotated_q = function(q, cos, sin)
            rotated_k = function(k, cos, sin)
        else:
            output = function(q, k, cos, sin)
            if not isinstance(output, (tuple, list)) or len(output) != 2:
                raise RuntimeError("Paired-QK apply_rotary_pos_emb did not return two tensors")
            (rotated_q, rotated_k) = output
    except TypeError as error:
        raise RuntimeError(
            f"RoPE call failed; layout={layout}, signature={inspect.signature(function)}"
        ) from error
    if not isinstance(rotated_q, torch.Tensor) or not isinstance(rotated_k, torch.Tensor):
        raise RuntimeError("apply_rotary_pos_emb did not return tensors")
    return (rotated_q, rotated_k)


@torch.inference_mode()
def capture_all_attention_logits(model, inputs, sites: tuple[AttentionSite, ...]):
    boxes: dict[int, dict[str, object]] = {site.layer_zero_based: {} for site in sites}
    handles = []
    for site in sites:
        box = boxes[site.layer_zero_based]

        def projection_hook(name, target):

            def hook(_module, _inputs, output):
                target[name] = output[:, -2:, :].detach()

            return hook

        def attention_pre_hook(_module, _args, kwargs, target=box):
            rope = kwargs.get("position_embeddings")
            if not isinstance(rope, (tuple, list)) or len(rope) < 2:
                raise RuntimeError(
                    "Attention forward did not expose (cos, sin) position_embeddings; this model/Transformers combination needs a reviewed adapter"
                )
            target["rope"] = tuple((_slice_sequence(value) for value in rope[:2]))

        handles.extend(
            (
                site.attention.q_proj.register_forward_hook(projection_hook("q", box)),
                site.attention.k_proj.register_forward_hook(projection_hook("k", box)),
                site.attention.register_forward_pre_hook(attention_pre_hook, with_kwargs=True),
            )
        )
    try:
        model(**inputs, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    result = {}
    for site in sites:
        attention = site.attention
        box = boxes[site.layer_zero_based]
        if set(box) != {"q", "k", "rope"}:
            raise RuntimeError(f"Layer {site.layer_zero_based} capture incomplete: {sorted(box)}")
        (batch, sequence, _) = box["q"].shape
        if sequence != 2:
            raise RuntimeError("Portable Q/K capture must retain exactly two tokens")
        q = _unpack_query_projection(box["q"], site)
        if box["k"].shape[-1] != site.k_projection_width:
            raise RuntimeError(
                f"Layer {site.layer_zero_based}: captured k width {box['k'].shape[-1]} changed from audited width {site.k_projection_width}"
            )
        k = box["k"].reshape(batch, sequence, site.num_kv_heads, site.head_dim)
        q = _apply_norm(getattr(attention, "q_norm", None), q).transpose(1, 2)
        k = _apply_norm(getattr(attention, "k_norm", None), k).transpose(1, 2)
        rope = _rope_function(attention)
        try:
            (q, k) = _apply_rotary_position_embeddings(rope, q, k, *box["rope"])
        except RuntimeError as error:
            raise RuntimeError(
                f"Layer {site.layer_zero_based} RoPE call failed: {error}"
            ) from error
        if k.shape[1] != q.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
        scaling = float(getattr(attention, "scaling", site.head_dim ** (-0.5)))
        logits = (q[:, :, -1, :] * k[:, :, -2, :]).sum(dim=-1) * scaling
        result[site.layer_zero_based] = logits.detach().float().cpu()
    return result


def topology_receipt(model_path: Path, model, config, loader_name: str) -> dict:
    (stack_path, sites) = attention_sites(model)
    raw_device_map = getattr(model, "hf_device_map", {}) or {}
    placement_counts = {}
    for placement in raw_device_map.values():
        label = str(placement)
        placement_counts[label] = placement_counts.get(label, 0) + 1
    return {
        "model_path": str(model_path.resolve()),
        "model_type": getattr(config, "model_type", "unknown"),
        "architectures": list(getattr(config, "architectures", ()) or ()),
        "loader": loader_name,
        "hf_device_map_module_counts": placement_counts,
        "cuda_only_placement": not any(
            (str(value).lower() in {"cpu", "disk", "meta"} for value in raw_device_map.values())
        ),
        "text_layer_stack": stack_path,
        "num_text_layers": len(text_layers(model)[1]),
        "eligible_attention_layers_zero_based": [site.layer_zero_based for site in sites],
        "eligible_attention_layers_one_based": [site.layer_zero_based + 1 for site in sites],
        "attention_sites": [
            {
                "layer_zero_based": site.layer_zero_based,
                "layer_one_based": site.layer_zero_based + 1,
                "module_path": site.module_path,
                "attention_class": site.attention.__class__.__name__,
                "attention_kind": site.attention_kind,
                "num_query_heads": site.num_heads,
                "num_kv_heads": site.num_kv_heads,
                "head_dim": site.head_dim,
                "q_projection_width": site.q_projection_width,
                "k_projection_width": site.k_projection_width,
                "q_projection_layout": site.q_projection_layout,
                "output_gate_excluded_from_qk_logit": site.q_projection_layout
                == "per_head_query_output_gate",
                "rope_call_layout": _rope_call_layout(_rope_function(site.attention)),
                "rope_signature": str(inspect.signature(_rope_function(site.attention))),
            }
            for site in sites
        ],
        "complete": True,
    }
