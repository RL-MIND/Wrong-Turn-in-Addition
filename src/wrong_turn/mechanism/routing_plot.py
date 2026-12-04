import csv
import json
import random
from collections import Counter
from pathlib import Path


def carry_potential(question, position, answer_length):
    values = [int(part.strip()) for part in question.split("+")]
    if len(values) != 3 or any(value <= 0 for value in values):
        raise ValueError("Expected three positive operands")
    if len(str(sum(values))) != answer_length or not 0 <= position < answer_length:
        raise ValueError("Question and answer position disagree")
    scale = 10 ** (answer_length - 1 - position)
    return sum(value % scale for value in values) / scale


def routing_points(sources, records, heads=(24, 27)):
    lookup = {}
    for record in records:
        key = (str(record["source"]), record["case"], int(record["head"]))
        if key in lookup:
            raise ValueError("Duplicate routing record: " + str(key))
        lookup[key] = record
    points = []
    seen = set()
    for row in sorted(sources, key=lambda r: (int(r["answer_position"]), r["cohort"], r["source"])):
        source = str(row["source"])
        if source in seen:
            raise ValueError("Repeated source: " + source)
        seen.add(source)
        position = int(row["answer_position"])
        cohort = row["cohort"]
        if cohort not in ("first_error", "correct"):
            raise ValueError("Unknown cohort: " + cohort)
        cases = ("A", "B", "C") if cohort == "first_error" else ("B",)
        for case in cases:
            digit = int(row["original_digit"] if case == "B" else row["alternative_digit"])
            question = row["flip_question"] if case == "C" else row["original_question"]
            truth = row["flip_answer"] if case == "C" else row["original_answer"]
            if str(sum(int(x) for x in question.split("+"))) != truth:
                raise ValueError("Question and ground truth disagree")
            preferred = []
            tied = False
            for head in heads:
                key = (source, case, head)
                if key not in lookup:
                    raise ValueError("Missing routing record: " + str(key))
                record = lookup[key]
                if int(record["answer_position"]) != position or record["cohort"] != cohort:
                    raise ValueError("Routing record and source metadata disagree")
                if record["carry_transition"] != row["carry_transition"]:
                    raise ValueError("Routing record and carry transition disagree")
                best = tuple(int(x) for x in str(record["argmax_digits"]).split("_"))
                candidates = {(digit - 1) % 10, digit, (digit + 1) % 10}
                if not best or len(best) != len(set(best)) or not set(best) <= candidates:
                    raise ValueError("Invalid local candidate argmax")
                if best == (digit,):
                    preferred.append(head)
                elif len(best) > 1 and digit in best:
                    tied = True
            status = (
                "tied_candidate"
                if tied
                else (
                    "assigned"
                    if len(preferred) == 1
                    else "both_heads" if len(preferred) == 2 else "neither_head"
                )
            )
            points.append(
                {
                    "source": source,
                    "answer_position": position,
                    "cohort": cohort,
                    "case": case,
                    "label": case if cohort == "first_error" else "Correct",
                    "carry_transition": row["carry_transition"],
                    "input_digit": digit,
                    "carry_potential": carry_potential(question, position, len(truth)),
                    "head": preferred[0] if status == "assigned" else "",
                    "status": status,
                }
            )
    unknown = {key[0] for key in lookup} - seen
    if unknown:
        raise ValueError("Routing records contain sources absent from sources.json")
    return points


def plot_routing(sources, records, output, seed=20260924, config=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    heads = config["claim2"]["heads_zero_based"] if config else (24, 27)
    layer = config["claim2"]["routing_layer_one_based"] if config else 34
    if not heads:
        raise ValueError("This model uses recurrent writes instead of routing heads")
    points = routing_points(sources, records, heads)
    if not points:
        raise ValueError("No routing points to plot")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "fig5_routing_points.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    colors = {"Correct": "#777777", "A": "#d62728", "B": "#1f77b4", "C": "#2ca02c"}
    offsets = {"Correct": -0.17, "A": 0.17, "B": 0.06, "C": -0.06}
    outputs = []
    for position in sorted({point["answer_position"] for point in points}):
        local = [point for point in points if point["answer_position"] == position]
        placed = {}
        fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
        for point in local:
            if point["status"] != "assigned":
                continue
            label, head = point["label"], point["head"]
            jitter = random.Random(str((seed, point["source"], label))).uniform(-0.014, 0.014)
            offset = offsets[label] * (1 if head == heads[0] else -1)
            y = (0 if head == heads[0] else 1) + offset + jitter
            placed[(point["source"], label)] = (point["carry_potential"], y)
        for source in sorted({p["source"] for p in local if p["cohort"] == "first_error"}):
            a = placed.get((source, "A"))
            if a is None:
                continue
            for case in ("B", "C"):
                other = placed.get((source, case))
                if other is not None:
                    ax.plot(
                        [a[0], other[0]],
                        [a[1], other[1]],
                        color=colors[case],
                        alpha=0.13,
                        linewidth=0.6,
                        zorder=1,
                    )
        for label in ("Correct", "A", "B", "C"):
            coordinates = [xy for (_, name), xy in placed.items() if name == label]
            if coordinates:
                xs, ys = zip(*coordinates)
                ax.scatter(
                    xs,
                    ys,
                    color=colors[label],
                    marker="o" if label == "Correct" else "^",
                    s=13,
                    alpha=0.45,
                    linewidths=0,
                    zorder=2,
                )
        for boundary in (1, 2):
            ax.axvline(boundary, color="#777777", linewidth=0.7, linestyle="--", zorder=0)
        ax.axhline(0.5, color="#bbbbbb", linewidth=0.5, zorder=0)
        ax.set(
            xlim=(0, 3),
            ylim=(-0.28, 1.28),
            yticks=(0, 1),
            yticklabels=tuple(f"L{layer}H{head}" for head in heads),
            xlabel=rf"Carry potential $\Phi_{{{position}}}$",
        )
        ax.grid(axis="x", linewidth=0.4, alpha=0.25)
        legend = [
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o" if label == "Correct" else "^",
                color=colors[label],
                label="Correct" if label == "Correct" else "Case " + label,
                markersize=5,
            )
            for label in colors
        ]
        legend += [
            Line2D([], [], color=colors[case], linewidth=1, label="A–" + case)
            for case in ("B", "C")
        ]
        ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        unresolved = sum(point["status"] != "assigned" for point in local)
        if unresolved:
            ax.set_title(
                f"p = {position}; unresolved head assignments: {unresolved}/{len(local)}",
                fontsize=10,
            )
        path = output / f"fig5_routing_pos{position}.png"
        fig.savefig(path, dpi=220)
        plt.close(fig)
        outputs.append(str(path))
    return {"figures": outputs, "assignments": dict(Counter(point["status"] for point in points))}


def plot_routing_files(sources, routing, output, config=None):
    rows = json.loads(Path(sources).read_text(encoding="utf-8"))
    with Path(routing).open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    return plot_routing(rows, records, output, config=config)
