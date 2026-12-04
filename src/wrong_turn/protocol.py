import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    width: int
    answer_length: int
    entropy_layers: tuple
    lower_head: tuple = ()
    higher_head: tuple = ()
    innovation_layers: tuple = ()


MODELS = {
    "qwen3_4b": ModelSpec("Qwen3-4B-Instruct-2507", 10, 11, (34, 35, 36), (34, 24), (34, 27)),
    "qwen3_30b": ModelSpec("Qwen3-30B-A3B-Instruct-2507", 20, 21, (47, 48), (47, 3), (47, 5)),
    "qwen35_4b": ModelSpec("Qwen3.5-4B", 15, 16, (30, 31, 32), innovation_layers=(29, 30, 31)),
    "qwen38_27b": ModelSpec("Qwen3.8-27B", 24, 25, (62, 63, 64), innovation_layers=(61, 62, 63)),
    "gemma3_4b": ModelSpec("Gemma-3-4B-IT", 8, 9, (29, 30, 31, 32), (31, 5), (31, 4)),
}


def candidates(proposal):
    if type(proposal) is not int or not 0 <= proposal <= 9:
        raise ValueError("Proposal must be an integer digit")
    return (proposal, (proposal - 1) % 10, (proposal + 1) % 10)


def validate_scores(scores, digits):
    if set(scores) != set(digits) or any((not math.isfinite(scores[d]) for d in digits)):
        raise ValueError("Expected finite scores for exactly the local candidates")


def validate_entropies(entropies, digits):
    if set(entropies) != set(digits):
        raise ValueError("Missing or unexpected entropy candidate")
    sizes = {len(entropies[d]) for d in digits}
    if len(sizes) != 1 or not next(iter(sizes)):
        raise ValueError("Entropy vectors must have the same nonzero layer count")
    if any((not math.isfinite(v) or v < 0 for d in digits for v in entropies[d])):
        raise ValueError("Entropy must be finite and nonnegative")


def head_candidates(proposal, lower_scores, higher_scores):
    digits = candidates(proposal)
    for scores in (lower_scores, higher_scores):
        validate_scores(scores, digits)
    low = min(digits, key=lambda d: (-lower_scores[d], d)) == proposal
    high = min(digits, key=lambda d: (-higher_scores[d], d)) == proposal
    if low == high:
        return (digits, "unresolved")
    return ((proposal, (proposal + (1 if low else -1)) % 10), "low" if low else "high")


def head_correction(proposal, lower_scores, higher_scores, entropies):
    validate_entropies(entropies, candidates(proposal))
    (allowed, route) = head_candidates(proposal, lower_scores, higher_scores)
    winners = [
        min(allowed, key=lambda d: (entropies[d][layer], d))
        for layer in range(len(entropies[proposal]))
    ]
    return (winners[0] if len(set(winners)) == 1 else proposal, route)


def entropy_only(proposal, entropies):
    digits = candidates(proposal)
    validate_entropies(entropies, digits)
    winners = [
        min(digits, key=lambda d: (entropies[d][layer], digits.index(d)))
        for layer in range(len(entropies[proposal]))
    ]
    return winners[0] if len(set(winners)) == 1 else proposal


def recurrent_correction(proposal, energies, entropies):
    digits = candidates(proposal)
    validate_scores(energies, digits)
    validate_entropies(entropies, digits)
    if any((e < 0 for e in energies.values())):
        raise ValueError("Innovation energies must be nonnegative")
    direction = min((-1, 1), key=lambda sign: (energies[(proposal + sign) % 10], sign))
    neighbor = (proposal + direction) % 10
    return (
        neighbor
        if all((a < b for (a, b) in zip(entropies[neighbor], entropies[proposal])))
        else proposal
    )
