from __future__ import annotations
from collections import Counter
import hashlib
import itertools

POSITIONS = (0, 1, 3, 6, 9)
TRANSITIONS = ((0, 1), (1, 0), (1, 2), (2, 1))
COHORTS = ("first_error", "correct")


def quota(position, before, after):
    if position not in POSITIONS or (before, after) not in TRANSITIONS:
        raise ValueError("Unknown position/carry transition")
    return 0 if position == 0 and 0 in (before, after) else 200


def expected_counts():
    return {
        (p, cohort, a, b): quota(p, a, b)
        for p in POSITIONS
        for cohort in COHORTS
        for (a, b) in TRANSITIONS
    }


def operands(question):
    pieces = tuple((part.strip() for part in question.split("+")))
    if len(pieces) != 3 or any(
        (len(x) != 10 or not x.isascii() or (not x.isdigit()) or (x[0] == "0") for x in pieces)
    ):
        raise ValueError("Expected exactly three natural ten-digit operands")
    return pieces


def canonical_question(question):
    return " + ".join(operands(question))


def source_key(question):
    return hashlib.sha256(canonical_question(question).encode()).hexdigest()


def answer_and_carries(question):
    values = operands(question)
    answer = str(sum(map(int, values)))
    carry = 0
    produced = [0] * 10
    for column in range(9, -1, -1):
        carry = (sum((int(x[column]) for x in values)) + carry) // 10
        produced[column] = carry
    return (answer, tuple(produced))


def same_column_flip(question, position, target_carry):
    if position not in POSITIONS:
        raise ValueError("Only the five requested positions are allowed")
    values = operands(question)
    (answer, carries) = answer_and_carries(question)
    if len(answer) != 11:
        return None
    old_carry = carries[position]
    if (old_carry, target_carry) not in TRANSITIONS:
        return None
    if not quota(position, old_carry, target_carry):
        return None
    delta = 10 * (target_carry - old_carry)
    original_digits = tuple((int(x[position]) for x in values))
    lower = 1 if position == 0 else 0
    for count in (2, 3):
        candidates = []
        for indices in itertools.combinations(range(3), count):
            required = sum((original_digits[i] for i in indices)) + delta
            for prefix in itertools.product(range(lower, 10), repeat=count - 1):
                last = required - sum(prefix)
                if not lower <= last <= 9:
                    continue
                digits = prefix + (last,)
                if any((original_digits[i] == new for (i, new) in zip(indices, digits))):
                    continue
                changed = list(values)
                for i, digit in zip(indices, digits):
                    changed[i] = values[i][:position] + str(digit) + values[i][position + 1 :]
                new_question = " + ".join(changed)
                (new_answer, new_carries) = answer_and_carries(new_question)
                if len(new_answer) != 11 or new_carries[position] != target_carry:
                    continue
                if [i for (i, (a, b)) in enumerate(zip(answer, new_answer)) if a != b] != [
                    position
                ]:
                    continue
                cost = sum((abs(original_digits[i] - d) for (i, d) in zip(indices, digits)))
                candidates.append((cost, indices, digits, new_question, new_answer))
        if candidates:
            (cost, indices, digits, q, a) = min(candidates)
            return {
                "question": q,
                "answer": a,
                "carry": target_carry,
                "edited_column": position,
                "edited_operands": list(indices),
                "new_digits": list(digits),
                "edit_cost": cost,
            }
    return None


def first_error(generation, answer):
    for i, truth in enumerate(answer):
        if i >= len(generation) or generation[i] != truth:
            return i
    return None if generation == answer else len(answer)


def target_margin(original_gt_score, flip_gt_score):
    return flip_gt_score - original_gt_score


def ppt_target_digits(rows):
    (original, flip) = ([], [])
    for row in rows:
        p = row["answer_position"]
        d = int(row["original_answer"][p])
        d_prime = int(row["flip_answer"][p])
        if (
            d != row["original_digit"]
            or d_prime != row["alternative_digit"]
            or abs(d_prime - d) != 1
        ):
            raise ValueError("Target symbols disagree with the original/Flip arithmetic answers")
        original.append(d)
        flip.append(d_prime)
    return (original, flip)


def make_triplet(
    *,
    question,
    generation,
    position,
    cohort,
    target_carry,
    flip,
    flip_generation,
    origin,
    selection_index,
):
    question = canonical_question(question)
    (answer, carries) = answer_and_carries(question)
    if len(answer) != 11 or position not in POSITIONS or cohort not in COHORTS:
        raise ValueError("Invalid source geometry/cohort")
    (a, b) = (carries[position], int(target_carry))
    if not quota(position, a, b):
        raise ValueError("Attempted to fill an excluded position/transition")
    expected = same_column_flip(question, position, b)
    if expected is None or flip != expected:
        raise ValueError("Counterfactual differs from the strict same-column construction")
    wrong = int(flip["answer"][position])
    if cohort == "first_error":
        if first_error(generation, answer) != position or generation[position] != str(wrong):
            raise ValueError("Case A is not the requested natural off-by-one first error")
    elif generation[: position + 1] != answer[: position + 1]:
        raise ValueError("Correct cohort source is not correct through the target")
    if flip_generation[: position + 1] != flip["answer"][: position + 1]:
        raise ValueError("Case C must be naturally correct through the target")
    row = {
        "source": source_key(question),
        "answer_position": position,
        "cohort": cohort,
        "carry_from": a,
        "carry_to": b,
        "carry_transition": f"{a}->{b}",
        "original_question": question,
        "original_answer": answer,
        "original_generation": generation,
        "flip_question": flip["question"],
        "flip_answer": flip["answer"],
        "flip_generation": flip_generation,
        "original_digit": int(answer[position]),
        "alternative_digit": wrong,
        "origin": origin,
        "selection_index": selection_index,
        "edit": flip,
        "case_A_origin": "natural" if cohort == "first_error" else "digit_intervention",
    }
    return row


def cells(row):
    p = row["answer_position"]
    return [
        {
            "source": row["source"],
            "answer_position": p,
            "cohort": row["cohort"],
            "case": case,
            "question": q,
            "answer": a,
            "input_digit": digit,
            "prefix": a[:p] + str(digit),
        }
        for (case, q, a, digit) in (
            ("A", row["original_question"], row["original_answer"], row["alternative_digit"]),
            ("B", row["original_question"], row["original_answer"], row["original_digit"]),
            ("C", row["flip_question"], row["flip_answer"], row["alternative_digit"]),
        )
    ]


def coverage(rows):
    counts = Counter(
        ((r["answer_position"], r["cohort"], r["carry_from"], r["carry_to"]) for r in rows)
    )
    return [
        {
            "position": p,
            "cohort": cohort,
            "carry_from": a,
            "carry_to": b,
            "expected": wanted,
            "observed": counts[p, cohort, a, b],
            "missing": max(0, wanted - counts[p, cohort, a, b]),
        }
        for ((p, cohort, a, b), wanted) in expected_counts().items()
    ]


def validate_manifest(rows, require_complete=True):
    seen = set()
    seen_equivalent = set()
    for row in rows:
        if row["source"] in seen:
            raise ValueError("Source reused across cohorts or positions")
        seen.add(row["source"])
        rebuilt = make_triplet(
            question=row["original_question"],
            generation=row["original_generation"],
            position=row["answer_position"],
            cohort=row["cohort"],
            target_carry=row["carry_to"],
            flip=row["edit"],
            flip_generation=row["flip_generation"],
            origin=row["origin"],
            selection_index=row["selection_index"],
        )
        if rebuilt != row:
            raise ValueError("Manifest row disagrees with recomputed arithmetic and generations")
        equivalent = {
            tuple(sorted(operands(row[key]))) for key in ("original_question", "flip_question")
        }
        if seen_equivalent & equivalent:
            raise ValueError("Original/Flip permutation-equivalent question reused across sources")
        seen_equivalent.update(equivalent)
    table = coverage(rows)
    if any((r["observed"] > r["expected"] for r in table)):
        raise ValueError("A stratum exceeds its prescribed quota")
    if require_complete and any((r["missing"] for r in table)):
        raise ValueError("Required quotas are incomplete; inspect coverage.csv")
    return table
