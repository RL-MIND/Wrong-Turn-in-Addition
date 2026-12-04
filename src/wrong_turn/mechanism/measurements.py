from __future__ import annotations
import csv
import itertools
import json
from pathlib import Path
from .sampling import cells, ppt_target_digits


def _write(path, rows):
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _meta(row):
    return {key: row[key] for key in ("source", "answer_position", "cohort", "carry_transition")}


class Worker:

    def __init__(self, model_path, config, manifest, batch_size=8, parallel_conditions=4):
        from .model import Model

        self.engine = Model(model_path, config, batch_size, parallel_conditions)
        self.config = config
        self.batch_size = batch_size
        self.parallel_conditions = parallel_conditions
        rows = json.loads(Path(manifest).read_text(encoding="utf-8"))
        self.rows = {row["source"]: row for row in rows}

    def __call__(self, task, destination):
        selected = [self.rows[source] for source in task["source_ids"]]
        selected.sort(key=lambda row: (row["answer_position"], row["cohort"], row["source"]))
        (measurements, addresses) = ([], [])
        for _, group in itertools.groupby(
            selected, key=lambda row: (row["answer_position"], row["cohort"])
        ):
            rows = list(group)
            for start in range(0, len(rows), self.batch_size):
                batch = rows[start : start + self.batch_size]
                if task["stage"] == "claim1":
                    measurements.extend(self.claim1(batch))
                elif task["stage"] == "claim23":
                    (data, routes) = self.claim23(batch)
                    measurements.extend(data)
                    addresses.extend(routes)
                else:
                    raise ValueError(task["stage"])
        _write(destination / "measurements.csv", measurements)
        _write(destination / "address_scores.csv", addresses)
        return {
            "sources": len(selected),
            "measurements": len(measurements),
            "address_scores": len(addresses),
            "stage": task["stage"],
        }

    def _records(self, rows, metrics, baseline, condition, **extra):
        result = []
        for i, row in enumerate(rows):
            record = {**_meta(row), "condition": condition, **extra}
            if extra.get("stage") == "claim1":
                record.update(
                    margin_d_t_GT=row["original_digit"],
                    margin_d_prime_t_GT=row["alternative_digit"],
                )
            for name, values in metrics.items():
                if extra.get("stage") == "claim1" and name not in (
                    "target_margin",
                    "gt_top1",
                    "top_token_id",
                ):
                    continue
                record[name] = values[i]
                if baseline is not None and name != "top_token_id":
                    record["delta_" + name] = values[i] - baseline[name][i]
            result.append(record)
        return result

    def _verify_target_predictions(self, captured, rows):
        n = len(rows)
        predictions = captured["logits"].argmax(1).cpu().tolist()
        expected = [int(row["original_generation"][row["answer_position"]]) for row in rows]
        expected += [row["alternative_digit"] for row in rows]
        token_ids = self.engine.digit_ids.cpu().tolist()
        if predictions != [token_ids[d] for d in expected]:
            raise RuntimeError(
                "Live pre-target greedy predictions differ from the sampled natural generations; do not reuse the manifest with changed numerics/model/prompt"
            )

    def claim1(self, rows):
        (engine, config) = (self.engine, self.config["claim1"])
        original = [
            engine.prompt(
                row["original_question"], row["original_answer"][: row["answer_position"]]
            )
            for row in rows
        ]
        counterfactual = [
            engine.prompt(row["flip_question"], row["flip_answer"][: row["answer_position"]])
            for row in rows
        ]
        for left, right in zip(original, counterfactual):
            if len(engine.tokenizer.encode(left, add_special_tokens=False)) != len(
                engine.tokenizer.encode(right, add_special_tokens=False)
            ):
                raise RuntimeError("DPCF prompts have unequal tokenized lengths")
        captured = engine.capture(original + counterfactual)
        self._verify_target_predictions(captured, rows)
        n = len(rows)
        (truth, alternative) = ppt_target_digits(rows)
        baseline = engine.metric(captured["logits"][:n], truth, alternative)
        flip_baseline = engine.metric(captured["logits"][n:], truth, alternative)
        output = self._records(rows, baseline, None, "baseline_original", stage="claim1")
        output += self._records(rows, flip_baseline, None, "baseline_flip", stage="claim1")
        operations = []
        for layer in config["layers_one_based"]:
            for kind in config["components"]:
                operations.append(
                    {
                        "name": f"patch_L{layer}_{kind}",
                        "layer": layer - 1,
                        "kind": kind,
                        "replacement": captured["components"][layer - 1, kind][n:],
                        "experiment": "margin",
                    }
                )
        mode = "rescue" if rows[0]["cohort"] == "first_error" else "induction"
        sign = 1 if mode == "rescue" else -1
        for site in config["steering_sites"]:
            (layer, kind) = (site["layer"], site["kind"])
            x = captured["components"][layer - 1, kind][:n]
            flip_x = captured["components"][layer - 1, kind][n:]
            for value in config["lambdas"]:
                operations.append(
                    {
                        "name": f"{mode}_L{layer}_{kind}_lambda_{value:g}",
                        "layer": layer - 1,
                        "kind": kind,
                        "replacement": x + sign * value * (x - flip_x),
                        "experiment": mode,
                        "lambda": value,
                    }
                )
        for operation, metrics in engine.patched(
            original, operations, truth, alternative, self.parallel_conditions
        ):
            if operation.get("lambda") == 0:
                if any(
                    (
                        abs(a - b) > 0.05
                        for (a, b) in zip(metrics["target_margin"], baseline["target_margin"])
                    )
                ):
                    raise RuntimeError("lambda=0 did not reproduce the baseline within 0.05 logit")
            output += self._records(
                rows,
                metrics,
                baseline,
                operation["name"],
                stage="claim1",
                experiment=operation["experiment"],
                layer=operation["layer"] + 1,
                component=operation["kind"],
                steering_lambda=operation.get("lambda", ""),
            )
        return output

    def claim23(self, rows):
        engine = self.engine
        n = len(rows)
        position = rows[0]["answer_position"]
        triplets = [cells(row) for row in rows]
        prompts = {
            case: [
                engine.prompt(triplet[i]["question"], triplet[i]["prefix"]) for triplet in triplets
            ]
            for (i, case) in enumerate(("A", "B", "C"))
        }
        for case in prompts:
            for row, prompt in zip(rows, prompts[case]):
                ids = engine.tokenizer.encode(prompt, add_special_tokens=False)
                expected = row["original_digit"] if case == "B" else row["alternative_digit"]
                if engine.tokenizer.decode([ids[-1]]) != str(expected):
                    raise RuntimeError("Last token is not the read-in digit")
                if (
                    position > 0
                    and engine.tokenizer.decode([ids[-2]]) != row["original_answer"][position - 1]
                ):
                    raise RuntimeError("Routing key is not at the pre-target token")
        captured = engine.capture(prompts["A"] + prompts["B"] + prompts["C"])
        state = {
            case: engine.select(captured, slice(i * n, (i + 1) * n))
            for (i, case) in enumerate(("A", "B", "C"))
        }
        truth = [int(row["original_answer"][position + 1]) for row in rows]
        baseline = {case: engine.metric(state[case]["logits"], truth) for case in state}
        output = []
        for case in state:
            output += self._records(
                rows,
                baseline[case],
                None,
                "baseline_" + case,
                stage="claim23",
                experiment="endpoint",
                recipient_case=case,
            )
        for recipient, donor in (("A", "B"), ("B", "A")):
            operations = []
            direction = recipient + "_from_" + donor
            for layer in range(len(engine.layers)):
                for kind in ("attention", "mlp"):
                    operations.append(
                        {
                            "name": f"{direction}_L{layer + 1}_{kind}",
                            "layer": layer,
                            "kind": kind,
                            "replacement": state[donor]["components"][layer, kind],
                            "experiment": "component_scan",
                        }
                    )
            if position >= 0:
                for heads in self.config["claim2"]["head_groups"]:
                    label = "_".join((f"H{h}" for h in heads))
                    for mode in ("single_edge", "full_pattern"):
                        operations.append(
                            {
                                "name": f"{direction}_edge_{label}_{mode}",
                                "layer": engine.routing_layer - 1,
                                "kind": "heads",
                                "heads": heads,
                                "replacement": engine.head_replacement(
                                    state[recipient], state[donor], heads, mode
                                ),
                                "experiment": "edge_" + mode,
                            }
                        )
            for operation, metrics in engine.patched(
                prompts[recipient], operations, truth, parallel_conditions=self.parallel_conditions
            ):
                output += self._records(
                    rows,
                    metrics,
                    baseline[recipient],
                    operation["name"],
                    stage="claim23",
                    experiment=operation["experiment"],
                    recipient_case=recipient,
                    donor_case=donor,
                    layer=operation["layer"] + 1,
                    component=operation["kind"],
                    heads="_".join(map(str, operation.get("heads", ()))),
                )
        if self.config["claim2"].get("innovation_layers"):
            from .recurrent import measure_recurrent

            for row, triplet in zip(rows, triplets):
                target = [int(row["original_answer"][row["answer_position"] + 1])]
                for name, recipient, donor, kind, group, logits, base in measure_recurrent(engine, triplet, self.config):
                    output += self._records(
                        [row], engine.metric(logits, target), engine.metric(base, target), name,
                        stage="claim23", experiment="recurrent", recipient_case=recipient,
                        donor_case=donor, component=kind, layers="_".join(map(str, group)),
                    )
            return output, []
        scan_layers = self.config["claim2"].get("head_scan_layers_one_based", [engine.routing_layer])
        for layer in scan_layers:
            engine.set_attention(layer - 1)
            scan = engine.capture(prompts["A"] + prompts["B"], components=False)
            scans = {case: engine.select(scan, slice(i * n, (i + 1) * n))
                     for i, case in enumerate(("A", "B"))}
            for recipient, donor in (("A", "B"), ("B", "A")):
                operations = []
                for head in range(engine.site.num_heads):
                    for mode in self.config["claim2"]["head_scan_modes"]:
                        name = f"{recipient}_from_{donor}_H{head}_{mode}"
                        if layer != engine.routing_layer:
                            name = f"{recipient}_from_{donor}_L{layer}_H{head}_{mode}"
                        operations.append({
                            "name": name, "layer": layer - 1, "kind": "heads", "heads": (head,),
                            "replacement": engine.head_replacement(scans[recipient], scans[donor], (head,), mode),
                        })
                for operation, metrics in engine.patched(prompts[recipient], operations, truth,
                                                          parallel_conditions=self.parallel_conditions):
                    output += self._records(
                        rows, metrics, baseline[recipient], operation["name"],
                        stage="claim23", experiment="head_full_pattern", recipient_case=recipient,
                        donor_case=donor, layer=layer, component="heads",
                        heads=str(operation["heads"][0]),
                    )
        engine.set_attention(engine.routing_layer - 1)
        interventions = (
            ("A", "B", "Q"),
            ("B", "A", "Q"),
            ("A", "C", "K"),
            ("C", "A", "K"),
            ("A", "B", "V"),
            ("B", "A", "V"),
            ("A", "C", "V"),
            ("C", "A", "V"),
            ("A", "B", "Q_freeze_edge"),
            ("A", "C", "K_freeze_edge"),
        )
        for recipient in ("A", "B", "C"):
            operations = []
            for target, donor, component in interventions:
                if target != recipient:
                    continue
                for heads in self.config["claim2"]["head_groups"]:
                    label = "_".join((f"H{h}" for h in heads))
                    operations.append(
                        {
                            "name": f"{target}_{component}_from_{donor}_{label}",
                            "layer": engine.routing_layer - 1,
                            "kind": "heads",
                            "heads": heads,
                            "replacement": engine.head_replacement(
                                state[target], state[donor], heads, component
                            ),
                            "donor": donor,
                            "qkv_component": component,
                        }
                    )
            for operation, metrics in engine.patched(
                prompts[recipient], operations, truth, parallel_conditions=self.parallel_conditions
            ):
                if operation["qkv_component"] == "K_freeze_edge":
                    for metric in ("next_gt_margin", "vocabulary_entropy"):
                        if any(
                            (
                                abs(a - b) > 0.05
                                for (a, b) in zip(metrics[metric], baseline[recipient][metric])
                            )
                        ):
                            raise RuntimeError(
                                "K patch with its only affected edge frozen did not reproduce baseline"
                            )
                output += self._records(
                    rows,
                    metrics,
                    baseline[recipient],
                    operation["name"],
                    stage="claim23",
                    experiment="qkv",
                    recipient_case=recipient,
                    donor_case=operation["donor"],
                    layer=engine.routing_layer,
                    component=operation["qkv_component"],
                    heads="_".join(map(str, operation["heads"])),
                )
        addresses = self.addresses(rows, triplets)
        return (output, addresses)

    def addresses(self, rows, triplets):
        engine = self.engine
        (metadata, unique) = ([], {})
        for row, triplet in zip(rows, triplets):
            for cell in triplet:
                d = cell["input_digit"]
                for candidate in ((d - 1) % 10, d, (d + 1) % 10):
                    prefix = cell["answer"][: row["answer_position"]] + str(candidate)
                    prompt = engine.prompt(cell["question"], prefix)
                    if prompt not in unique:
                        unique[prompt] = len(unique)
                    metadata.append((row, cell["case"], d, candidate, unique[prompt]))
        prompts = list(unique)
        scores = []
        for start in range(0, len(prompts), self.batch_size):
            captured = engine.capture(prompts[start : start + self.batch_size], components=False)
            scores.extend(engine.edge_scores(captured))
        result = []
        for row, case, d, candidate, index in metadata:
            for head_index, head in enumerate(self.config["claim2"]["heads_zero_based"]):
                result.append(
                    {
                        **_meta(row),
                        "case": case,
                        "input_digit": d,
                        "candidate_digit": candidate,
                        "head": head,
                        "attention_logit": scores[index][head_index],
                    }
                )
        return result


def make_worker(**kwargs):
    return Worker(**kwargs)
