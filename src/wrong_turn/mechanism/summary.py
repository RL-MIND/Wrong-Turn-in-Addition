from __future__ import annotations
from collections import defaultdict
import csv
import random
import json
from pathlib import Path
import numpy as np
from .workers import validate_receipt
from .configuration import read_manifest, recurrent_conditions


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_strata(strata, repeats, seed):
    if not strata or repeats < 1:
        raise ValueError("Empty bootstrap input")
    rng = np.random.default_rng(seed)
    draws = np.zeros(repeats)
    mean = 0.0
    for label in sorted(strata):
        values = np.asarray(strata[label], dtype=np.float64)
        if values.ndim != 1 or not len(values) or (not np.isfinite(values).all()):
            raise ValueError("Bootstrap observations must be a nonempty finite vector")
        mean += float(values.mean()) / len(strata)
        for start in range(0, repeats, 250):
            size = min(250, repeats - start)
            indices = rng.integers(0, len(values), (size, len(values)))
            draws[start : start + size] += values[indices].mean(axis=1) / len(strata)
    return (mean, draws)


def expected_conditions(stage, cohort, position, config):
    if stage == "claim1":
        conditions = {"baseline_original", "baseline_flip"}
        conditions |= {
            f"patch_L{layer}_{kind}" for layer in range(1, config["architecture"]["num_hidden_layers"] + 1) for kind in ("attention", "mlp")
        }
        mode = "rescue" if cohort == "first_error" else "induction"
        conditions |= {
            f"{mode}_L{site['layer']}_{site['kind']}_lambda_{value:g}"
            for site in config["claim1"]["steering_sites"]
            for value in config["claim1"]["lambdas"]
        }
        return conditions
    conditions = {"baseline_A", "baseline_B", "baseline_C"}
    for direction in ("A_from_B", "B_from_A"):
        conditions |= {
            f"{direction}_L{layer}_{kind}"
            for layer in range(1, config["architecture"]["num_hidden_layers"] + 1)
            for kind in ("attention", "mlp")
        }
        routing_layer = config["claim2"]["routing_layer_one_based"]
        for layer in config["claim2"].get("head_scan_layers_one_based", [routing_layer]):
            tag = "" if layer == routing_layer else f"L{layer}_"
            conditions |= {f"{direction}_{tag}H{head}_{mode}"
                           for head in range(config["architecture"]["num_attention_heads"])
                           for mode in config["claim2"]["head_scan_modes"]}
        if position >= 0:
            conditions |= {
                f"{direction}_edge_{'_'.join((f'H{h}' for h in heads))}_{mode}"
                for heads in config["claim2"]["head_groups"]
                for mode in ("single_edge", "full_pattern")
            }
    interventions = [("A", "B", "Q"), ("B", "A", "Q")]
    if position >= 0:
        interventions += [
            ("A", "C", "K"),
            ("C", "A", "K"),
            ("A", "B", "V"),
            ("B", "A", "V"),
            ("A", "C", "V"),
            ("C", "A", "V"),
            ("A", "B", "Q_freeze_edge"),
            ("A", "C", "K_freeze_edge"),
        ]
    conditions |= {
        f"{recipient}_{component}_from_{donor}_{'_'.join((f'H{h}' for h in heads))}"
        for (recipient, donor, component) in interventions
        for heads in config["claim2"]["head_groups"]
    }
    conditions |= {item[0] for item in recurrent_conditions(config)}
    return conditions


def summarize(*, run_root, manifest, config, output, make_figures=True):
    (root, destination) = (Path(run_root), Path(output))
    if not (root / "_SUCCESS").is_file():
        raise RuntimeError("Experiment run is incomplete")
    identity = json.loads((root / "run_identity.json").read_text(encoding="utf-8"))
    (rows, metadata) = read_manifest(manifest)
    if metadata["config"] != config:
        raise RuntimeError("Summary config differs from the data protocol")
    if identity["provenance"]["config"] != config:
        raise RuntimeError("Experiments and summary use different configurations")
    if identity["provenance"]["sources"] != rows:
        raise RuntimeError("Experiments and summary use different cases")
    lookup = {row["source"]: row for row in rows}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "_SUCCESS").unlink(missing_ok=True)
    groups = defaultdict(lambda: defaultdict(list))
    route_records = []
    observed_sources = defaultdict(set)
    for task in identity["tasks"]:
        directory = root / "tasks" / task["id"]
        validate_receipt(directory, identity["identity"], task)
        (seen, baselines, steering) = (defaultdict(set), defaultdict(dict), defaultdict(dict))
        with (directory / "measurements.csv").open(encoding="utf-8", newline="") as stream:
            for record in csv.DictReader(stream):
                source = record["source"]
                if source not in task["source_ids"]:
                    raise RuntimeError("A task emitted an unassigned source")
                row = lookup[source]
                condition = record["condition"]
                if condition in seen[source]:
                    raise RuntimeError("Duplicate source/condition measurement")
                seen[source].add(condition)
                for key in ("answer_position", "cohort", "carry_transition"):
                    if str(record[key]) != str(row[key]):
                        raise RuntimeError("Measurement metadata disagrees with manifest")
                (p, cohort, carry) = (
                    row["answer_position"],
                    row["cohort"],
                    row["carry_transition"],
                )
                if record["stage"] != task["stage"]:
                    raise RuntimeError("Measurement stage disagrees with its assigned task")
                if task["stage"] == "claim1" and (
                    int(record["margin_d_t_GT"]),
                    int(record["margin_d_prime_t_GT"]),
                ) != (row["original_digit"], row["alternative_digit"]):
                    raise RuntimeError(
                        "Target margin uses different digits from the paper definitions"
                    )
                metrics = (
                    ("target_margin", "delta_target_margin", "gt_top1")
                    if task["stage"] == "claim1"
                    else (
                        "next_gt_margin",
                        "vocabulary_entropy",
                        "delta_next_gt_margin",
                        "delta_vocabulary_entropy",
                    )
                )
                for metric in metrics:
                    if record.get(metric, "") != "":
                        value = float(record[metric])
                        if not np.isfinite(value):
                            raise RuntimeError("Nonfinite endpoint")
                        groups[task["stage"], p, cohort, condition, metric][carry].append(value)
                if task["stage"] == "claim23" and condition.startswith("baseline_"):
                    baselines[source][condition[-1]] = record
                if task["stage"] == "claim1" and record.get("experiment") in (
                    "rescue",
                    "induction",
                ):
                    steering[source][condition] = float(record["delta_target_margin"])
                    sign = -1 if row["cohort"] == "first_error" else 1
                    groups["claim1", p, cohort, condition, "directed_margin_effect"][carry].append(
                        sign * float(record["delta_target_margin"])
                    )
        for source in task["source_ids"]:
            row = lookup[source]
            if seen[source] != expected_conditions(
                task["stage"], row["cohort"], row["answer_position"], config
            ):
                raise RuntimeError(f"Incomplete or unexpected intervention grid for {source}")
            if source in observed_sources[task["stage"]]:
                raise RuntimeError("Source assigned to multiple tasks in the same stage")
            observed_sources[task["stage"]].add(source)
            if task["stage"] == "claim1" and config["claim1"]["steering_sites"]:
                mode = "rescue" if row["cohort"] == "first_error" else "induction"
                sign = -1 if mode == "rescue" else 1
                for value in config["claim1"]["lambdas"]:
                    control = steering[source][f"{mode}_L36_mlp_lambda_{value:g}"]
                    for layer, kind in ((24, "attention"), (34, "mlp")):
                        measured = steering[source][f"{mode}_L{layer}_{kind}_lambda_{value:g}"]
                        groups[
                            "claim1",
                            row["answer_position"],
                            row["cohort"],
                            f"{mode}_L{layer}_{kind}_minus_L36_mlp_lambda_{value:g}",
                            "paired_directed_effect_vs_control",
                        ][row["carry_transition"]].append(sign * (measured - control))
            if task["stage"] == "claim23":
                baseline = baselines[source]
                for other in ("B", "C"):
                    for metric in ("next_gt_margin", "vocabulary_entropy"):
                        difference = float(baseline["A"][metric]) - float(baseline[other][metric])
                        groups[
                            "claim23",
                            row["answer_position"],
                            row["cohort"],
                            f"A_minus_{other}",
                            metric,
                        ][row["carry_transition"]].append(difference)
        if task["stage"] == "claim23":
            score_path = directory / "address_scores.csv"
            by_edge = defaultdict(list)
            if score_path.exists():
                with score_path.open(encoding="utf-8", newline="") as stream:
                    for record in csv.DictReader(stream):
                        by_edge[record["source"], record["case"], int(record["head"])].append(
                            record
                        )
            for source in task["source_ids"]:
                row = lookup[source]
                for case in ("A", "B", "C"):
                    for head in config["claim2"]["heads_zero_based"]:
                        scores = by_edge.pop((source, case, head), [])
                        d = row["original_digit"] if case == "B" else row["alternative_digit"]
                        if len(scores) != 3 or {int(x["candidate_digit"]) for x in scores} != {
                            (d - 1) % 10,
                            d,
                            (d + 1) % 10,
                        }:
                            raise RuntimeError("Incomplete three-candidate address sweep")
                        if any(
                            (
                                not np.isfinite(float(x["attention_logit"]))
                                or int(x["input_digit"]) != d
                                for x in scores
                            )
                        ):
                            raise RuntimeError(
                                "Invalid address sweep digit or nonfinite attention logit"
                            )
                        maximum = max((float(x["attention_logit"]) for x in scores))
                        best = sorted(
                            (
                                int(x["candidate_digit"])
                                for x in scores
                                if float(x["attention_logit"]) == maximum
                            )
                        )
                        raw = (row["original_digit"] - row["carry_from"]) % 10
                        target_carry = (
                            min(row["carry_from"], row["carry_to"])
                            if head == config["claim2"]["heads_zero_based"][0]
                            else max(row["carry_from"], row["carry_to"])
                        )
                        expected_digit = (raw + target_carry) % 10
                        record = {
                            "source": source,
                            "answer_position": row["answer_position"],
                            "cohort": row["cohort"],
                            "carry_transition": row["carry_transition"],
                            "case": case,
                            "head": head,
                            "argmax_digits": "_".join(map(str, best)),
                            "expected_low_high_digit": expected_digit,
                            "expected_in_argmax": int(expected_digit in best),
                            "unique_expected_argmax": int(best == [expected_digit]),
                            "input_in_argmax": int(d in best),
                            "unique_argmax": int(len(best) == 1),
                        }
                        route_records.append(record)
                        for metric in (
                            "expected_in_argmax",
                            "unique_expected_argmax",
                            "input_in_argmax",
                            "unique_argmax",
                        ):
                            groups[
                                "routing",
                                row["answer_position"],
                                row["cohort"],
                                f"{case}_H{head}",
                                metric,
                            ][row["carry_transition"]].append(record[metric])
            if by_edge:
                raise RuntimeError("Unexpected routing address rows")
    if any((observed_sources[stage] != set(lookup) for stage in ("claim1", "claim23"))):
        raise RuntimeError("Source coverage is incomplete")
    route_lookup = {(r["source"], r["case"], r["head"]): r for r in route_records}
    for record in route_records:
        if record["case"] == "A":
            c = route_lookup[record["source"], "C", record["head"]]
            value = int(record["argmax_digits"] == c["argmax_digits"])
            groups[
                "routing",
                record["answer_position"],
                record["cohort"],
                f"A_C_H{record['head']}",
                "argmax_set_preserved",
            ][record["carry_transition"]].append(value)
    repeats = int(config["bootstrap_repeats"])
    seed = int(config["bootstrap_seed"])
    summary = []
    saved_draws = {}
    for index, (key, strata) in enumerate(sorted(groups.items())):
        (stage, position, cohort, condition, metric) = key
        labels = set(strata) == (
            {"1->2", "2->1"} if position == 0 else {"0->1", "1->0", "1->2", "2->1"}
        )
        if not labels or any((len(values) != config["quota_per_cohort_position_transition"] for values in strata.values())):
            raise RuntimeError(f"Wrong per-carry measurement count at {key}")
        for label, local in [("macro", strata)] + [
            (label, {label: values}) for (label, values) in sorted(strata.items())
        ]:
            local_seed = seed + random.Random(repr((key, label))).randrange(2**32)
            (mean, draws) = bootstrap_strata(local, repeats, local_seed)
            summary.append(
                {
                    "stage": stage,
                    "position": position,
                    "cohort": cohort,
                    "condition": condition,
                    "metric": metric,
                    "carry": label,
                    "n_sources": sum(map(len, local.values())),
                    "mean": mean,
                    "ci_low": float(np.quantile(draws, 0.025)),
                    "ci_high": float(np.quantile(draws, 0.975)),
                }
            )
            if (
                stage == "claim1"
                and condition.startswith("patch_")
                and (metric == "delta_target_margin")
            ):
                saved_draws[position, condition, label, cohort] = (mean, draws)
        if index % 100 == 0:
            print(f"summarize: {index + 1}/{len(groups)} endpoint groups", flush=True)
    comparisons = []
    for (position, condition, label, cohort), (mean, draws) in saved_draws.items():
        if cohort != "correct":
            continue
        (other_mean, other_draws) = saved_draws[position, condition, label, "first_error"]
        difference = draws - other_draws
        comparisons.append(
            {
                "position": position,
                "condition": condition,
                "carry": label,
                "contrast": "Correct_minus_FirstError_delta_margin",
                "mean": mean - other_mean,
                "ci_low": float(np.quantile(difference, 0.025)),
                "ci_high": float(np.quantile(difference, 0.975)),
            }
        )
    write_csv(destination / "endpoint_summary.csv", summary)
    write_csv(destination / "claim1_group_comparison.csv", comparisons)
    write_csv(destination / "routing_sources.csv", route_records)
    if make_figures:
        plot_summary(summary, config, destination / "figures")
        from .routing_plot import plot_routing

        if route_records:
            plot_routing(rows, route_records, destination / "figures", config=config)
    audit = {
        "sources_per_stage": {stage: len(values) for (stage, values) in observed_sources.items()},
        "positions": list(config["positions"]),
        "complete": True,
        "summary_rows": len(summary),
        "error_basin": False,
        "correction": False,
        "scientific_significance_not_a_pass_criterion": True,
    }
    (destination / "summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (destination / "_SUCCESS").write_text(json.dumps(audit), encoding="utf-8")
    return audit


def plot_summary(summary, config, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(exist_ok=True)
    if config["model"] != "Qwen3-4B-Instruct-2507":
        return plot_appendix(summary, config, output)
    values = {
        (r["stage"], r["position"], r["cohort"], r["condition"], r["metric"]): r
        for r in summary
        if r["carry"] == "macro"
    }
    for p in config["positions"]:
        (fig, axes) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        for ax, kind in zip(axes, ("attention", "mlp")):
            for cohort in ("correct", "first_error"):
                rows = [
                    values["claim1", p, cohort, f"patch_L{layer}_{kind}", "delta_target_margin"]
                    for layer in range(1, config["architecture"]["num_hidden_layers"] + 1)
                ]
                x = list(range(1, config["architecture"]["num_hidden_layers"] + 1))
                ax.plot(x, [r["mean"] for r in rows], label=cohort)
                ax.fill_between(
                    x, [r["ci_low"] for r in rows], [r["ci_high"] for r in rows], alpha=0.15
                )
            ax.set(
                title=f"pos{p}: {kind} module patch",
                xlabel="Layer (1-based)",
                ylabel="Delta target margin",
            )
            ax.axhline(0, color="gray", linewidth=0.6)
            ax.legend()
        fig.savefig(output / f"claim1_margin_pos{p}.png", dpi=180)
        plt.close(fig)
        (fig, axes) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        for ax, cohort, mode in zip(axes, ("first_error", "correct"), ("rescue", "induction")):
            for site in config["claim1"]["steering_sites"]:
                rows = [
                    values[
                        "claim1",
                        p,
                        cohort,
                        f"{mode}_L{site['layer']}_{site['kind']}_lambda_{v:g}",
                        "gt_top1",
                    ]
                    for v in config["claim1"]["lambdas"]
                ]
                ax.plot(
                    config["claim1"]["lambdas"],
                    [100 * r["mean"] for r in rows],
                    marker="o",
                    label=f"L{site['layer']} {site['kind']}",
                )
                ax.fill_between(
                    config["claim1"]["lambdas"],
                    [100 * r["ci_low"] for r in rows],
                    [100 * r["ci_high"] for r in rows],
                    alpha=0.12,
                )
            ax.set(
                title=f"pos{p}: {mode}",
                xlabel="lambda",
                ylabel="Original GT accuracy (%)",
                ylim=(0, 100),
            )
            ax.legend()
        fig.savefig(output / f"claim1_steering_pos{p}.png", dpi=180)
        plt.close(fig)
        for cohort in ("first_error", "correct"):
            (fig, axes) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
            for ax, metric in zip(axes, ("next_gt_margin", "vocabulary_entropy")):
                rows = [
                    values["claim23", p, cohort, f"baseline_{case}", metric]
                    for case in ("A", "B", "C")
                ]
                y = np.array([r["mean"] for r in rows])
                ax.errorbar(
                    [0, 1, 2],
                    y,
                    yerr=np.maximum(
                        0,
                        [
                            y - np.array([r["ci_low"] for r in rows]),
                            np.array([r["ci_high"] for r in rows]) - y,
                        ],
                    ),
                    fmt="o",
                    capsize=4,
                )
                ax.set_xticks([0, 1, 2], ["A", "B", "C"])
                ax.set(title=f"pos{p}: {cohort}", ylabel=metric)
            fig.savefig(output / f"claim3_baseline_pos{p}_{cohort}.png", dpi=180)
            plt.close(fig)
            (fig, axes) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
            for ax, direction in zip(axes, ("A_from_B", "B_from_A")):
                for kind in ("attention", "mlp"):
                    rows = [
                        values[
                            "claim23",
                            p,
                            cohort,
                            f"{direction}_L{layer}_{kind}",
                            "delta_next_gt_margin",
                        ]
                        for layer in range(1, config["architecture"]["num_hidden_layers"] + 1)
                    ]
                    ax.plot(range(1, config["architecture"]["num_hidden_layers"] + 1), [r["mean"] for r in rows], label=kind)
                    ax.fill_between(
                        range(1, config["architecture"]["num_hidden_layers"] + 1),
                        [r["ci_low"] for r in rows],
                        [r["ci_high"] for r in rows],
                        alpha=0.12,
                    )
                ax.set(
                    title=f"pos{p} {cohort}: {direction}",
                    xlabel="Layer (1-based)",
                    ylabel="Delta next-GT margin",
                )
                ax.axhline(0, color="gray", linewidth=0.6)
                ax.legend()
            fig.savefig(output / f"claim2_components_pos{p}_{cohort}.png", dpi=180)
            plt.close(fig)
            (fig, axes) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
            for ax, direction in zip(axes, ("A_from_B", "B_from_A")):
                for mode in config["claim2"]["head_scan_modes"]:
                    rows = [
                        values[
                            "claim23",
                            p,
                            cohort,
                            f"{direction}_H{head}_{mode}",
                            "delta_next_gt_margin",
                        ]
                        for head in range(32)
                    ]
                    ax.plot(range(32), [r["mean"] for r in rows], label=mode)
                    ax.fill_between(
                        range(32),
                        [r["ci_low"] for r in rows],
                        [r["ci_high"] for r in rows],
                        alpha=0.12,
                    )
                ax.set(
                    title=f"pos{p} {cohort}: {direction}",
                    xlabel="Head index (0-based)",
                    ylabel="Delta next-GT margin",
                )
                ax.axhline(0, color="gray", linewidth=0.6)
                ax.legend()
            fig.savefig(output / f"claim2_heads_pos{p}_{cohort}.png", dpi=180)
            plt.close(fig)
            for name, predicate in (
                ("claim2_edge", lambda c: "_edge_H" in c),
                ("claim3_qkv", lambda c: any((token in c for token in ("_Q_", "_K_", "_V_")))),
            ):
                conditions = sorted(
                    {
                        key[3]
                        for key in values
                        if key[:3] == ("claim23", p, cohort) and predicate(key[3])
                    }
                )
                if not conditions:
                    continue
                (fig, axes) = plt.subplots(
                    1, 2, figsize=(15, max(4, len(conditions) * 0.25)), constrained_layout=True
                )
                for ax, metric in zip(axes, ("delta_next_gt_margin", "delta_vocabulary_entropy")):
                    rows = [
                        values["claim23", p, cohort, condition, metric] for condition in conditions
                    ]
                    y = np.arange(len(rows))
                    point = np.asarray([r["mean"] for r in rows])
                    errors = np.maximum(
                        0,
                        [
                            point - np.asarray([r["ci_low"] for r in rows]),
                            np.asarray([r["ci_high"] for r in rows]) - point,
                        ],
                    )
                    ax.errorbar(point, y, xerr=errors, fmt="o", markersize=3, capsize=2)
                    ax.set_yticks(y, conditions, fontsize=7)
                    ax.axvline(0, color="gray", linewidth=0.6)
                    ax.set(title=f"pos{p} {cohort}", xlabel=metric)
                fig.savefig(output / f"{name}_pos{p}_{cohort}.png", dpi=180)
                plt.close(fig)


def plot_appendix(summary, config, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    values = {(r["stage"], r["position"], r["cohort"], r["condition"], r["metric"]): r
              for r in summary if r["carry"] == "macro"}
    layers = list(range(1, config["architecture"]["num_hidden_layers"] + 1))
    directions = ("A_from_B", "B_from_A")

    def line(ax, x, records, label):
        ax.plot(x, [r["mean"] for r in records], label=label)
        ax.fill_between(x, [r["ci_low"] for r in records],
                        [r["ci_high"] for r in records], alpha=0.15)

    for position in config["positions"]:
        for cohort in ("first_error", "correct"):
            def get(condition, metric="delta_next_gt_margin", stage="claim23"):
                return values[stage, position, cohort, condition, metric]

            fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
            for ax, direction in zip(axes, directions):
                for kind in ("attention", "mlp"):
                    label = "Attention / DeltaNet" if kind == "attention" else "FFN"
                    line(ax, layers, [get(f"{direction}_L{n}_{kind}") for n in layers], label)
                ax.set(xlabel="Layer (1-based)", ylabel="Delta next-GT margin", title=direction)
                ax.axhline(0, color="gray", linewidth=0.6)
                ax.legend()
            fig.savefig(output / f"claim2_components_pos{position}_{cohort}.png", dpi=200)
            plt.close(fig)

            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            for ax, metric in zip(axes, ("next_gt_margin", "vocabulary_entropy")):
                records = [get("baseline_" + case, metric) for case in ("A", "B", "C")]
                y = np.array([r["mean"] for r in records])
                err = np.maximum(0, [y - np.array([r["ci_low"] for r in records]),
                                      np.array([r["ci_high"] for r in records]) - y])
                ax.errorbar(range(3), y, yerr=err, fmt="o", capsize=4)
                ax.set(xticks=range(3), xticklabels=("A", "B", "C"), ylabel=metric)
            fig.savefig(output / f"claim3_baseline_pos{position}_{cohort}.png", dpi=200)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            for kind in ("attention", "mlp"):
                records = [get(f"patch_L{n}_{kind}", "delta_target_margin", "claim1") for n in layers]
                line(ax, layers, records, "Attention / DeltaNet" if kind == "attention" else "FFN")
            ax.set(xlabel="Layer (1-based)", ylabel="Delta target margin")
            ax.legend()
            fig.savefig(output / f"claim1_margin_pos{position}_{cohort}.png", dpi=200)
            plt.close(fig)

            route = config["claim2"]["routing_layer_one_based"]
            if route is not None:
                heads = range(config["architecture"]["num_attention_heads"])
                def condition(direction, layer, head):
                    tag = "" if layer == route else f"L{layer}_"
                    return f"{direction}_{tag}H{head}_full_pattern"
                matrix = np.array([[get(condition(directions[0], n, h))["mean"] -
                                    get(condition(directions[1], n, h))["mean"]
                                    for h in heads] for n in layers])
                extent = max(0.1, float(np.abs(matrix).max()))
                fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
                im = ax.imshow(matrix, aspect="auto", origin="lower", cmap="RdBu_r",
                               norm=SymLogNorm(0.1, vmin=-extent, vmax=extent),
                               extent=(-0.5, len(heads) - 0.5, 0.5, len(layers) + 0.5))
                for head in config["claim2"]["heads_zero_based"]:
                    ax.scatter(head, route, marker="o", facecolors="none", edgecolors="black")
                    ax.annotate(f"L{route}H{head}", (head, route), xytext=(4, 4), textcoords="offset points")
                ax.set(xlabel="Attention head (0-based)", ylabel="Layer (1-based)", title=config["model"])
                fig.colorbar(im, ax=ax, label="Delta margin A from B minus B from A")
                fig.savefig(output / f"appendix_head_scan_pos{position}_{cohort}.png", dpi=220)
                plt.close(fig)

            families = (("recurrent", lambda name: "_recurrent_" in name),
                        ("qkv", lambda name: any(t in name for t in ("_Q_", "_K_", "_V_"))),
                        ("edge", lambda name: "_edge_H" in name))
            for family, predicate in families:
                conditions = sorted({key[3] for key in values
                                     if key[:3] == ("claim23", position, cohort) and predicate(key[3])})
                if not conditions:
                    continue
                fig, axes = plt.subplots(1, 2, figsize=(15, max(4, len(conditions) * 0.27)), layout="constrained")
                for ax, metric in zip(axes, ("delta_next_gt_margin", "delta_vocabulary_entropy")):
                    records = [get(name, metric) for name in conditions]
                    x = np.array([r["mean"] for r in records])
                    err = np.maximum(0, [x - np.array([r["ci_low"] for r in records]),
                                          np.array([r["ci_high"] for r in records]) - x])
                    ax.errorbar(x, range(len(records)), xerr=err, fmt="o", capsize=2)
                    ax.set(yticks=range(len(records)), yticklabels=conditions, xlabel=metric)
                    ax.tick_params(axis="y", labelsize=7)
                    ax.axvline(0, color="gray", linewidth=0.6)
                fig.savefig(output / f"appendix_{family}_pos{position}_{cohort}.png", dpi=200)
                plt.close(fig)
