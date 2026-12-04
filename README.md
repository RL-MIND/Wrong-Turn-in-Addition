# A Wrong Turn in Addition

Code for *A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs*.

This repository investigates how a wrong arithmetic digit is generated, how reading it back changes subsequent computation, and how routing and entropy can guide correction. The main workflow is:

**Generate matched cases → run causal interventions → summarize measurements and plot trends.**

The walkthrough uses **Qwen3-4B-Instruct-2507** and the included question pool. It does not require our original server directories. The main-model suite implements carry interventions, read-back component/head scans, target-edge interventions and A/B/C margin/entropy comparisons. See [Figure coverage](#figure-coverage) for analyses still being integrated.

[![Paper overview: arithmetic error generation, read-back routing and downstream measurements](assets/fig1.png)](assets/fig1.pdf)

## Repository layout

```text
assets/fig1.pdf
assets/fig1.png
configs/mechanism.json
scripts/mechanism.py
data/raw/num3len10-100000-plus-91113.pkl
src/wrong_turn/mechanism/
src/wrong_turn/protocol.py
src/wrong_turn/routing.py
src/wrong_turn/recurrent.py
src/wrong_turn/baselines/
src/wrong_turn/plots.py
tests/
```

`assets/` stores paper figures for the README; click the overview image to open the original PDF. `configs/` defines the protocol. `mechanism/` contains case generation, interventions, aggregation and mechanism plots. Routing, recurrent-state measurement and correction decisions are shared by the correction runners. Generated cases, activations and results remain local.

## Installation

Use Python 3.10 or newer and a CUDA-compatible PyTorch environment. The commands run directly from the repository; no package installation is needed beyond the dependencies in `requirements.txt`. Run commands from the repository root:

```bash
git clone https://github.com/THA-NJU/Wrong-Turn-in-Addition.git
cd Wrong-Turn-in-Addition
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

Download `Qwen/Qwen3-4B-Instruct-2507`, including its weights, configuration and tokenizer, and set its local directory. Loading is local-only; the original `Qwen3-4B` checkpoint is a different model.

```bash
export MODEL_PATH=/absolute/path/to/Qwen3-4B-Instruct-2507
export GPUS=0
export CASE_DIR="$PWD/data/qwen3_4b/mechanism"
export RUN_DIR="$PWD/runs/qwen3_4b/mechanism"
```

For multiple GPUs, use a list such as `GPUS=0,1`. The mechanism suite distributes work across workers, each loading the main model on its assigned GPU. Start with the conservative batch settings below. Install a PyTorch wheel suitable for your CUDA environment. The recorded main-model validation environment used PyTorch `2.11.0+cu128`, Transformers `5.13.0`, Accelerate `1.14.0`, NumPy `2.2.6`, h5py `3.12.1` and Matplotlib `3.10.9`. These are tested versions, not a complete environment lock or a guarantee for other versions.

## Dataset and matched cases

The included pool contains **91,113 candidate questions**, each adding three ten-digit positive integers with an eleven-digit answer:

```text
data/raw/num3len10-100000-plus-91113.pkl
```

SHA-256: `700275e6ec7238a62643d66b88c03f69f3d72fe129bf28583b7db98b86211d3c`.

These are operands, not preselected errors or A/B/C cases. The generator obtains natural full-vocabulary greedy answers and constructs matched conditions at answer position `p`, counted from zero at the leftmost answer digit:

| Case | Context | Digit read back at `p` |
| --- | --- | --- |
| A | Original addition question | Naturally wrong adjacent digit in the first-error cohort |
| B | Same original question | Correct target digit replaces A's digit |
| C | Carry-counterfactual question | Same digit as A, now correct in the changed context |

All conditions use the corresponding correct prefix before `p`. A and B are paired read-back conditions on the same source. C must also be naturally correct through `p`; a suitable arithmetic answer alone is insufficient.

A separate **correct-control cohort** starts from an original trajectory naturally correct through `p`. Its A branch is an adjacent-digit intervention, not a natural error; B uses the original correct digit, and C uses the matched counterfactual context. Correctness after `p` is not required for selecting correct controls or C.

Case construction enforces:

- Only lower-significance operand digits change in the carry counterfactual; the target raw sum stays fixed.
- The input carry flips by one, and every non-target answer digit stays unchanged.
- Interior positions use `0→1`, `1→0`, `1→2` and `2→1`; position 0 uses only `1↔2` and its prompt-boundary key.
- Original/counterfactual operand permutations cannot be reused across selected sources, positions or cohorts. Routing scores do not select cases.

The configuration covers main position **1** and supplemental positions **0, 3, 6, 9**, with **200 sources per applicable cohort/position/transition**: 7,200 sources and 21,600 A/B/C condition rows. Balanced mechanism cohorts do not estimate natural error frequencies.

## Quick start

### Step 1 — Generate cases

The generation entry point is the `mine` stage of `scripts/mechanism.py`. It generates natural trajectories, selects eligible sources, constructs strict carry counterfactuals, and saves the matched cases:

```bash
python -B scripts/mechanism.py mine \
  --model-path "$MODEL_PATH" \
  --dataset data/raw/num3len10-100000-plus-91113.pkl \
  --data-root "$CASE_DIR" \
  --output-root "$RUN_DIR" \
  --gpus "$GPUS" \
  --generation-batch-size 1
```

The sampler uses the supplied pool first, then seeded synthetic candidates when necessary. This command targets the configured paper-scale quotas; it is not a small demonstration. `--max-sources` limits candidates examined, not accepted cases. If that budget is exhausted, inspect `coverage.csv` and resume with the same generation settings and a larger budget. An incomplete cohort is not marked successful.

| File under `CASE_DIR` | Contents |
| --- | --- |
| `sources.json` | Questions, truths, natural generations, positions, carry transitions and cohort labels |
| `cells.csv` | Explicit A/B/C contexts, prefixes and read-back digits |
| `coverage.csv` | Required, observed and missing counts per stratum |
| `generation_audit/` | Candidate-generation records |
| `manifest.json` | Configuration and input/model/code provenance |
| `checkpoint.json` | Mining resume state |
| `_SUCCESS` | Written after required quotas and construction checks pass |

Validate the generated cases:

```bash
python -B scripts/mechanism.py validate \
  --data-root "$CASE_DIR" \
  --output-root "$RUN_DIR"
```

Construction rules are implemented in [sampling.py](src/wrong_turn/mechanism/sampling.py) and [mining.py](src/wrong_turn/mechanism/mining.py).

### Step 2 — Run experiments on those cases

```bash
python -B scripts/mechanism.py run \
  --model-path "$MODEL_PATH" \
  --data-root "$CASE_DIR" \
  --output-root "$RUN_DIR" \
  --gpus "$GPUS" \
  --source-batch-size 1 \
  --parallel-conditions 1
```

This reads the saved manifest rather than resampling cases. It measures pre-target carry interventions, bidirectional A/B component and head interventions, target-edge and Q/K/V substitutions, and post-read-back endpoints. Raw measurements and worker receipts are saved under `RUN_DIR/experiments/`.

Keep the checkpoint, code, environment and protocol consistent between generation and measurement. Outputs are reused only when recorded identities match. Intervention settings are in [mechanism.json](configs/mechanism.json), [model.py](src/wrong_turn/mechanism/model.py) and [measurements.py](src/wrong_turn/mechanism/measurements.py).

### Step 3 — Summarize and draw figures

```bash
python -B scripts/mechanism.py summarize \
  --data-root "$CASE_DIR" \
  --output-root "$RUN_DIR"
```

Summarization checks required conditions, computes stratified bootstrap summaries, and generates plots without loading the model:

```text
runs/qwen3_4b/mechanism/
  experiments/
  summary/
    endpoint_summary.csv
    claim1_group_comparison.csv
    routing_sources.csv
    audit.json
    figures/
```

See [summary.py](src/wrong_turn/mechanism/summary.py) for aggregation and plotting. Use `--no-figures` to export tables only. The `all` stage runs generation, experiments and summarization in sequence with the same paths.

## Reading the phenomena and trends

Start with position 1, then examine supplemental positions separately. Below, `{p}` is the answer position and `{cohort}` is `first_error` or `correct`. Figures are in `RUN_DIR/summary/figures/`; CSV tables are in `RUN_DIR/summary/`.

| Question | Output | Comparison |
| --- | --- | --- |
| Does carry-sensitive computation affect the target decision? | `claim1_margin_pos{p}.png`, `claim1_group_comparison.csv` | Counterfactual-to-original patch effects across layers and FE/control cohorts |
| Can steering rescue or induce errors? | `claim1_steering_pos{p}.png` | Intervention strength versus target-decision changes |
| Where does read-back alter subsequent computation? | `claim2_components_pos{p}_{cohort}.png` | Bidirectional attention/MLP patch effects across layers |
| Which late heads carry the effect? | `claim2_heads_pos{p}_{cohort}.png` | Head-wise attention-pattern patch effects at L34 |
| Is the target edge causally involved? | `claim2_edge_pos{p}_{cohort}.png`, `claim3_qkv_pos{p}_{cohort}.png` | Target-edge and query/key/value substitutions |
| Does the incompatible branch remain distinguishable? | `claim3_baseline_pos{p}_{cohort}.png` | A/B/C next-digit ground-truth margin and predictive entropy |
| How do routing scores vary across sources? | `routing_sources.csv` | Per-source measurements for routing-address analysis |

The paper motivates carry-sensitive target control, localized read-back routing, and lower next-digit margins/higher entropy for incompatible branches relative to matched compatible controls. Assess these trends using measured means, uncertainty intervals and source-level records. The code does not filter cases or declare success based on whether a desired trend appears. Fresh samples and runtime differences need not reproduce the exact reported numbers.

## Inference-time correction

Correction uses separate test questions, not the selected mechanism cases or training sources. The public candidate pool is not a frozen correction test set. Supply a validated 1,000-question JSON file or supported plain-record pickle:

```bash
export TEST_PATH=/absolute/path/to/test_questions.json
python -m wrong_turn correct \
  --model qwen3_4b \
  --model-path "$MODEL_PATH" \
  --questions "$TEST_PATH" \
  --methods original,entropy_only,route \
  --gpus "$GPUS" \
  --output runs/qwen3_4b/correction

python -m wrong_turn plot \
  --input runs/qwen3_4b/correction/summary.json \
  --output runs/qwen3_4b/correction/figures/accuracy
```

Profiles also exist for `qwen3_30b`, `qwen35_4b`, `qwen38_27b` and `gemma3_4b`; use matching checkpoints and test geometry. Head-based correction independently reads back three candidates and adopts the selected cache. Recurrent correction uses native innovation energy and per-layer entropy checks. Supervised baselines additionally require complete, source-disjoint training features; the two-question exporter check is not such a dataset.

Decision rules are in [protocol.py](src/wrong_turn/protocol.py), head routing in [routing.py](src/wrong_turn/routing.py), recurrent measurements in [recurrent.py](src/wrong_turn/recurrent.py), and baseline inference in [evaluate.py](src/wrong_turn/baselines/evaluate.py).

## Figure coverage

The walkthrough produces mechanism diagnostic plots, not every camera-ready paper panel. Routing-address figure layouts, paired geometry/UMAP, probe-separability figures and cross-model mechanism pipelines still need integration. [docs/figures.md](docs/figures.md) maps figure inputs and remaining work. A fresh end-to-end run establishing the core trends with this release remains to be completed; smoke checks verify parts of the implementation, not the trends themselves.

For implementation checks:

```bash
python -B -m unittest discover -s tests -v
```

Detailed evidence is in [VALIDATION.md](VALIDATION.md). Local data registration, migration and feature preparation are documented in [data/README.md](data/README.md); they are not prerequisites for the bundled-pool main-model walkthrough.
