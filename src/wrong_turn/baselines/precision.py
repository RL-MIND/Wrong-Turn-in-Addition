from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


ALIASES = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
    "float32": "float32",
    "fp32": "float32",
    "float": "float32",
}


def weight_metadata(path):
    counts = Counter()
    headers = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        with file.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("Truncated safetensors header: " + file.name)
            size = struct.unpack("<Q", prefix)[0]
            if not 2 <= size <= min(32 * 1024**2, file.stat().st_size - 8):
                raise ValueError("Invalid safetensors header length: " + file.name)
            raw = stream.read(size)
        header = json.loads(raw)
        if not isinstance(header, dict):
            raise ValueError("Invalid safetensors header object: " + file.name)
        headers[file.name] = hashlib.sha256(prefix + raw).hexdigest()
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            dtype = tensor["dtype"]
            if not isinstance(dtype, str):
                raise ValueError("Invalid tensor dtype in " + file.name)
            if dtype == "BF16" or dtype.startswith("F"):
                counts[dtype] += 1
    if not headers or not counts:
        raise ValueError("No floating-point safetensors weights found")
    return {"floating_tensor_counts": dict(counts), "weight_header_sha256": headers}


def checkpoint_precision(path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    receipt = weight_metadata(path)
    declarations = {}
    selected = None
    for label, scope in (("text_config", config.get("text_config", {})), ("root", config)):
        choices = []
        for field in ("dtype", "torch_dtype"):
            value = scope.get(field)
            if value is None:
                continue
            name = str(value).removeprefix("torch.").lower()
            if name not in ALIASES:
                raise ValueError(f"Unsupported declared precision: {label}.{field}={value!r}")
            normalized = ALIASES[name]
            declarations[f"{label}.{field}"] = normalized
            choices.append(normalized)
        if len(set(choices)) > 1:
            raise ValueError("Conflicting dtype and torch_dtype in " + label)
        if choices and selected is None:
            selected = choices[0]
            receipt["selected_from"] = label
    receipt["declared_dtypes"] = declarations
    if selected is None:
        observed = set(receipt["floating_tensor_counts"])
        if len(observed) != 1 or next(iter(observed)) not in ("F16", "BF16"):
            raise ValueError(
                "Missing precision declaration and ambiguous/unsupported stored dtypes: "
                + json.dumps(receipt)
            )
        selected = {"F16": "float16", "BF16": "bfloat16"}[next(iter(observed))]
        receipt["selected_from"] = "uniform_safetensors_headers"
    if selected not in ("float16", "bfloat16"):
        raise ValueError(
            "This adapter requires declared or unambiguous stored FP16/BF16 weights: "
            + json.dumps(receipt)
        )
    stored_name = {"float16": "F16", "bfloat16": "BF16"}[selected]
    if stored_name not in receipt["floating_tensor_counts"]:
        raise ValueError(
            "Declared precision is absent from the stored floating weights: " + json.dumps(receipt)
        )
    receipt["selected_dtype"] = selected
    return selected, receipt
