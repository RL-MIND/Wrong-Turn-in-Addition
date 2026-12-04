# A Wrong Turn in Addition

Code candidate for *A Wrong Turn in Addition: Generation, Routing, and Correction of Arithmetic Errors in LLMs*.

Current work focuses on CPU data indexing and the figure input map in `docs/figures.md`. Qwen3-30B GPU validation is deferred. The data index consolidates references and reports source-family split collisions without copying or deleting historical datasets; see `data/README.md`.

This is a validation candidate, not the completed publication release. It is based on the supplied 31-page paper and server source snapshot from 2026-11-23. Historical numerical results have not been relabeled as outputs of the corrected implementation.

## Public question pool

The repository includes `data/raw/num3len10-100000-plus-91113.pkl`: 91,113 candidate questions with three ten-digit operands and eleven-digit sums. SHA-256: `700275e6ec7238a62643d66b88c03f69f3d72fe129bf28583b7db98b86211d3c`. This is the candidate arithmetic pool, not already selected A/B/C cases or a frozen evaluation set. Model generation and the paper's cohort/counterfactual checks determine eligible cases.

The main-model pool resolves to this bundled file when no local catalog entry is present. Supply your own model path; no original server dataset directory is required for this pool. Other private datasets, weights, generated features and run outputs remain ignored by Git.

```bash
export PYTHONPATH="$PWD/src"
python -m wrong_turn mechanism mine --model-path "$MODEL_PATH" --gpus 0 --output-root runs/qwen3_4b/mechanism
```

This mines the configured full cohorts and can be a substantial run. The repository remains a publication candidate with the limitations listed below.

## Layout

```text
configs/                 Paper mechanism configuration
src/wrong_turn/          Shared data, arithmetic, correction and analysis code
src/wrong_turn/mechanism/ Main-model sampling, interventions and aggregation
src/wrong_turn/baselines/ Supervised baselines and probe training
scripts/                 Experiment and validation entry points
tests/                   CPU protocol and regression checks
data/                    Ignored local catalog and external data references
```

Use an existing model-compatible environment first. `requirements.txt` lists dependencies, not a tested version lock. Validation records installed versions; the final release must pin the successfully tested environment.

The Qwen3-4B validation candidate v1 passed its 13 CPU checks and a real-model smoke check on an RTX 3090. `docs/validation_qwen3_4b_v1.json` records the exact source fingerprints and measured errors. Qwen3.5-4B subsequently passed the adapter check with the PyTorch recurrent fallback; see `docs/validation_qwen35_4b_v3.json`. `constraints-qwen3_4b-smoke.txt` records six installed dependency versions, not a complete environment lock or validation of all models. The current revision has 58 CPU checks. The server also verified registration of all five model/test inputs and the main-model pool, without copying or deleting raw data; see `docs/data_registration_v2.json`.

```bash
export PYTHONPATH="$PWD/src"
python -m wrong_turn --help
python -m unittest discover -s tests -v
```

## Mechanism experiments

The main position is 1; additional positions are 0, 3, 6 and 9. Internal positions require 200 sources per carry transition in each of the first-error and correct-control cohorts. Correct controls and counterfactuals must be naturally correct through the target position. All non-target answer digits remain fixed. Position 0 uses the prompt-boundary key and is reported separately.

```bash
python -m wrong_turn mechanism all --model-path "$MODEL_PATH" --dataset "$POOL_PATH" --output-root runs/qwen3_4b/mechanism --gpus 0
```

Mining writes a new manifest and refuses to resume under a different protocol. Existing full-answer-correct manifests must not be reused. Numeric replay and identity-patch checks fail closed. The current generator uses a deterministic adjacent-column DPCF construction; this is an explicit implementation choice within the paper's lower-column constraints.

The default mechanism dataset lives at `$WRONG_TURN_DATA/qwen3_4b/mechanism`, independently of the run output directory. Without `WRONG_TURN_DATA`, the root is the repository's ignored `data/` directory. Set `--data-root` explicitly to inspect a different manifest. If omitted, model and pool paths are resolved from the local catalog.

## Correction

```bash
python -m wrong_turn data --model qwen3_4b --role model --path "$MODEL_PATH"
python -m wrong_turn data --model qwen3_4b --role test --path "$TEST_JSON"
python -m wrong_turn correct --model qwen3_4b --gpus 0 --output runs/qwen3_4b/correction
```

Profiles: `qwen3_4b`, `qwen3_30b`, `qwen35_4b`, `qwen38_27b`, `gemma3_4b`. The default methods are Original, Entropy-only and Route/Recurrent+Entropy. Supervised methods additionally require registered source-disjoint training data; use `--methods original,target_state,next_state,dual_stream,re_prompting,steering`.

Head-based correction compares three independent cached read-backs, applies the paper's directional pair or unresolved three-candidate fallback, and adopts the chosen branch's complete cache. Recurrent correction uses innovation energy to propose a neighbor and strict entropy improvement at every configured layer to accept it. Next-state probes read the current greedy proposal once and directly predict the target digit. EOS pads missing answer positions as incorrect. All methods generate their own prefixes.

```bash
python -m wrong_turn plot --input runs/qwen3_4b/correction/summary.json --output runs/qwen3_4b/correction/figures/accuracy
```

## Validation and remaining scope

`scripts/validate_release.py` checks syntax, absence of code comments, CPU regression tests, and optionally actual Qwen3-4B cached Q/K, entropy, cache isolation and identity patches. Passing this smoke test does not reproduce the paper's numerical tables.

Use the registered model paths for a small cross-model adapter check:

```bash
python scripts/validate_adapters.py --gpus 0,2 --models qwen35_4b,gemma3_4b --output outputs/adapter_check
```

The models run sequentially in separate processes on the listed GPUs in round-robin order. Each uses one synthetic addition question. Checks cover native final projection, capture-only equivalence, independent cache copies, full-prefix entropy, cached greedy replay, and head decisions or recurrent innovation versus the native state update. All requested models are attempted even if a worker fails. One `release_adapter_check.tar.gz` contains the results and logs. Inventory includes checkpoint sizes for all registered models; no large model is loaded unless explicitly selected. A memory estimate is not a successful model validation.

For models that require multiple GPUs, add `--model-parallel`. Each worker then sees the complete GPU list and uses the loader's automatic placement, while models still run sequentially. Device assignments and precision provenance are included in the returned report.

```bash
python scripts/validate_adapters.py --gpus 0,1,2,3 --model-parallel --models gemma3_4b,qwen3_30b,qwen38_27b --output outputs/remaining_adapter_check
```

Precision selection reads explicit fields from the on-disk text configuration, then the top-level configuration, without treating a library-generated default as checkpoint metadata. If neither declares a dtype, fallback requires a single supported floating dtype in the stored weight headers. Conflicting, ambiguous or unsupported declarations fail explicitly. Header parsing follows the [safetensors format](https://github.com/safetensors/safetensors#format) and does not read the tensor payloads.

Still required before publication: validate all five model adapters, integrate the remaining cross-model mechanism and appendix figure pipelines, finish the complete per-figure input map, organize and verify the historical data catalog, pin environments, and review fresh full-run outputs. The paired local 5-NN geometry definition is implemented and tested but is not yet wired into the complete figure pipeline. No publish or push command is included in this candidate.
