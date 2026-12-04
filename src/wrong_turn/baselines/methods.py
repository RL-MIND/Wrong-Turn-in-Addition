METHODS = (
    "original",
    "re_prompting",
    "steering",
    "target_state",
    "dual_stream",
    "next_state",
    "entropy_only",
    "route",
)

TRAINED_METHODS = frozenset(
    ("re_prompting", "steering", "target_state", "dual_stream", "next_state")
)


def resolve_methods(value):
    names = value.split(",") if isinstance(value, str) else list(value)
    names = [name.strip() for name in names]
    if not names or any(name not in METHODS for name in names):
        raise ValueError("Use a comma-separated selection of: " + ", ".join(METHODS))
    if len(names) != len(set(names)):
        raise ValueError("Repeated correction method")
    return ["original"] + [name for name in names if name != "original"]
