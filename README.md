# A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs

[ICLR 2027] Official code of the paper "A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs".
---

## 🎯 Abstract

Despite rapid progress in mathematical reasoning, large language models remain surprisingly brittle on elementary arithmetic. We ask how a local arithmetic error becomes a persistent autoregressive trajectory, and whether evidence of that error survives after the model has committed to it. Using matched digit-preserved carry counterfactuals and causal interventions, we decompose multi-operand addition errors into generation, read-back routing, and downstream compatibility. Natural off-by-one carry errors are characterized by weakened carry-sensitive influence, while the emitted digit subsequently selects between local lower- and higher-carry continuation routes through a localized query–key interaction. Crucially, error propagation and error representation coexist: the model can continue along a wrong route while downstream states remain sensitive to whether the read-back digit is arithmetically compatible with its context. This delayed compatibility signal is visible in next-token behavior, entropy, and representation geometry, and enables a training-free mechanism-guided correction method that substantially improves exact-answer accuracy and outperforms most training-required baselines.

![Paper overview: arithmetic error generation, read-back routing and downstream measurements](assets/fig1.png)

---

## Repository Layout

```text
Wrong-Turn-in-Addition/
├── assets/
├── data/
│   └── raw/
├── src/
│   ├── generate.py
│   ├── experiment.py
│   ├── plot.py
│   ├── correction.py
│   ├── mechanism.py
│   └── wrong_turn/
│       ├── mechanism/
│       ├── baselines/
│       ├── protocol.py
│       ├── routing.py
│       └── recurrent.py
├── requirements.txt
└── README.md
```

`assets/` contains the paper figures. `data/` stores questions and generated cases. `src/wrong_turn/` implements case construction, causal interventions, correction methods and plotting. Experiment outputs are saved under `results/`.

---

## Installation

Use Python 3.10 or newer with a CUDA-compatible PyTorch environment.

```bash
cd Wrong-Turn-in-Addition
pip install -r requirements.txt
```

---

## Datasets

The repository includes `data/raw/num3len10-100000-plus-91113.pkl`: 91,113 candidate questions, each adding three ten-digit integers with an eleven-digit answer. These are original questions; the generation script selects matched cases from natural model outputs.

| Case | Question context | Digit read back at target position |
| --- | --- | --- |
| A | Original question | Naturally wrong adjacent digit |
| B | Original question | Correct digit |
| C | Carry-counterfactual question | Same digit as A, now correct |

The table describes the first-error cohort. A separate correct-control cohort starts with a naturally correct prefix; its A digit is an intervention. Both cohorts use the correct prefix before the target. C must be naturally correct through the target position.

Counterfactuals change only lower-significance operand digits, preserve the target raw sum and all non-target answer digits, and change the incoming carry by one. Sources and their operand permutations are disjoint across positions and cohorts. 

The default configuration uses target positions 0, 1, 3, 6 and 9, with 200 sources per applicable cohort/position/carry transition: 7,200 matched sources and 21,600 A/B/C rows. Position 1 is the main experiment. Details are in [config.json](src/wrong_turn/mechanism/config.json) and [sampling.py](src/wrong_turn/mechanism/sampling.py).

---

## Quick Start

Run commands from the repository root. Use the local path to **Qwen3-4B-Instruct-2507**, including its weights and tokenizer, in place of `/path/to/Qwen3-4B-Instruct-2507`.

### Step 1 — Generate matched cases

```bash
python src/generate.py --model-path /path/to/Qwen3-4B-Instruct-2507
```

This generates natural greedy answers, selects first-error and correct-control sources, and constructs matched A/B/C cases under `data/cases/`. It starts with the included question pool and uses seeded synthetic candidates when needed to fill the paper's quotas.

### Step 2 — Run causal experiments

```bash
python src/experiment.py --model-path /path/to/Qwen3-4B-Instruct-2507
```

This uses the saved cases for carry interventions, component/head scans, target-edge and Q/K/V substitutions, and downstream margin/entropy measurements. Results are saved under `results/mechanism/`.

### Step 3 — Generate figures

```bash
python src/plot.py
```

This aggregates the measurements and writes tables and figures to `results/mechanism/summary/`. Plotting does not load the model.

### Step 4 — Run correction experiments

Correction is evaluated separately on 1,000 held-out questions, not the selected mechanism cases. Supply a test-question JSON file or supported pickle:

```bash
python src/correction.py \
  --model qwen3_4b \
  --model-path /path/to/Qwen3-4B-Instruct-2507 \
  --questions /path/to/test_questions.json \
  --methods original,entropy_only,route \
  --output results/correction
```

| Method | Description |
| --- | --- |
| `original` | Full-vocabulary greedy decoding |
| `entropy_only` | Entropy-based candidate selection |
| `route` | Mechanism-guided correction with independent candidate read-backs |

Other model profiles and supervised baselines are implemented in `src/wrong_turn/`. Supervised baselines require separate training features; the included candidate pool is not a prepared training or test split.

---

## Key Arguments

| Argument | Description |
| --- | --- |
| `--model-path` | Local model checkpoint directory. |
| `--dataset` | Candidate question pickle for generation; defaults to the included pool. |
| `--data-root` | Matched-case directory; defaults to `data/cases`. Use the same directory for generation, experiments and plotting. |
| `--output-root` | Mechanism output directory; defaults to `results/mechanism`. |
| `--gpus` | GPU IDs, such as `0` or `0,1`; defaults to `0`. |
| `--generation-batch-size` | Natural-generation batch size; defaults to 1. |
| `--source-batch-size` | Experiment source batch size; defaults to 1. |
| `--max-sources` | Maximum candidate questions examined during generation, not the accepted-case quota. |

---

## Outputs

```text
data/cases/
├── sources.json
├── cells.csv
└── coverage.csv
results/mechanism/
├── experiments/
└── summary/
    ├── endpoint_summary.csv
    ├── claim1_group_comparison.csv
    ├── routing_sources.csv
    └── figures/
```

`sources.json` stores source questions and matched counterfactuals; `cells.csv` records the A/B/C conditions. `coverage.csv` shows the selected counts for each cohort, position and carry transition.

| Figure | Phenomenon to examine |
| --- | --- |
| `claim1_margin_pos{p}.png` | Carry-sensitive effects on target-digit decisions in first-error and correct-control cohorts. |
| `claim1_steering_pos{p}.png` | Error rescue or induction as intervention strength changes. |
| `claim2_components_pos{p}_{cohort}.png` | Where read-back changes subsequent computation. |
| `claim2_heads_pos{p}_{cohort}.png` | Late-head contributions to routing. |
| `claim2_edge_pos{p}_{cohort}.png`, `claim3_qkv_pos{p}_{cohort}.png` | Causal effects of target-edge and Q/K/V substitutions. |
| `claim3_baseline_pos{p}_{cohort}.png` | A/B/C differences in next-digit margins and predictive entropy. |

Here `{p}` is the target position and `{cohort}` is `first_error` or `correct`. Start with position 1, then compare supplemental positions. The paper predicts carry-sensitive target control, localized read-back routing, and lower margins/higher entropy for arithmetically incompatible branches. Compare these using the measured means and uncertainty intervals.

The current plotting pipeline covers these mechanism comparisons. Routing-address layouts, paired geometry/UMAP and probe-separability panels are not yet integrated into this entry point.

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wrongturn2027addition,
  title     = {{A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs}},
  author    = {},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {}
}
```

The author and public-paper URL fields are intentionally left blank and will be completed when available.

---

## 📞 Contact

For questions, bug reports or reproduction issues, please [open an issue on GitHub](https://github.com/THA-NJU/Wrong-Turn-in-Addition/issues).
