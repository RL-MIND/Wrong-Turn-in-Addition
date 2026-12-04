import hashlib
import json

TRANSITIONS = {(0, 1), (1, 0), (1, 2), (2, 1)}


def validate_operands(values, width):
    if len(values) != 3 or any(
        (type(v) is not int or not 10 ** (width - 1) <= v < 10**width for v in values)
    ):
        raise ValueError("Expected three positive operands with the configured width")


def source_id(values):
    return hashlib.sha256(json.dumps(sorted(values), separators=(",", ":")).encode()).hexdigest()


def arithmetic(values, position):
    answer = str(sum(values))
    if not 0 <= position < len(answer):
        raise ValueError("Answer position out of range")
    scale = 10 ** (len(answer) - 1 - position)
    raw = sum((v // scale % 10 for v in values))
    carry = sum((v % scale for v in values)) // scale
    return (answer, raw, carry)


def validate_pair(
    original, flipped, position, original_generation, flipped_generation, cohort, width=10
):
    for values in (original, flipped):
        validate_operands(values, width)
    (answer, raw, carry) = arithmetic(original, position)
    (alternative, flipped_raw, flipped_carry) = arithmetic(flipped, position)
    if len(answer) != width + 1 or len(alternative) != len(answer) or position >= len(answer) - 1:
        raise ValueError("Expected fixed-length answers with a next answer position")
    if (carry, flipped_carry) not in TRANSITIONS or raw != flipped_raw:
        raise ValueError("Expected an adjacent input-carry flip with unchanged target raw sum")
    scale = 10 ** (len(answer) - 1 - position)
    if any((a // scale != b // scale for (a, b) in zip(original, flipped))):
        raise ValueError("Only lower-significance operand digits may change")
    if [i for (i, (a, b)) in enumerate(zip(answer, alternative)) if a != b] != [position]:
        raise ValueError("All non-target answer digits must remain unchanged")
    if flipped_generation[: position + 1] != alternative[: position + 1]:
        raise ValueError("Counterfactual must be naturally correct through the target")
    if cohort == "first_error":
        if (
            original_generation[:position] != answer[:position]
            or original_generation[position : position + 1] != alternative[position]
        ):
            raise ValueError("Original must naturally produce its first error at the target")
    elif cohort == "correct":
        if original_generation[: position + 1] != answer[: position + 1]:
            raise ValueError("Correct control must be naturally correct through the target")
    else:
        raise ValueError("Unknown cohort")
    return {
        "source_id": source_id(original),
        "counterfactual_id": source_id(flipped),
        "position": position,
        "cohort": cohort,
        "carry_from": carry,
        "carry_to": flipped_carry,
        "answer": answer,
        "counterfactual_answer": alternative,
    }


def verify_source_splits(splits):
    owners = {}
    for split, pairs in splits.items():
        for original, flipped in pairs:
            for values in (original, flipped):
                identity = source_id(values)
                if identity in owners and owners[identity] != split:
                    raise ValueError("A source or counterfactual appears in multiple splits")
                owners[identity] = split
    return owners
