METHODS = {
    "original": "Original full-vocabulary greedy decoding",
    "re_prompting": "Re-prompting triggered by target-state MLP disagreement",
    "steering": "Final-block linear-probe steering",
    "target_state": "Target-state MLP replacement",
    "dual_stream": "Raw-sum and carry-potential dual-stream probes",
    "next_state": "Next-state MLP after one greedy read-back",
    "entropy_only": "Entropy-only candidate selection",
    "route": "Route+Entropy or Recurrent+Entropy, selected by model profile",
}

TRAINED_METHODS = frozenset(
    ("re_prompting", "steering", "target_state", "dual_stream", "next_state")
)


def resolve_methods(value):
    names = value.split(",") if isinstance(value, str) else list(value)
    names = [name.strip() for name in names]
    if names == ["all"]:
        return list(METHODS)
    if not names or any(name not in METHODS for name in names):
        raise ValueError("Use all or a comma-separated selection of: " + ", ".join(METHODS))
    if len(names) != len(set(names)):
        raise ValueError("Repeated correction method")
    return ["original"] + [name for name in names if name != "original"]
