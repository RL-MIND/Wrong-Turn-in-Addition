# Public pool and local data

The one public data exception is `raw/num3len10-100000-plus-91113.pkl`. It is tracked explicitly; all other raw files, catalogs, indexes, features and experiment outputs remain local. The pool is checked against SHA-256 `700275e6ec7238a62643d66b88c03f69f3d72fe129bf28583b7db98b86211d3c` and 91,113 distinct arithmetic sources before publication. The server publication helper copies the verified original without deleting it and relocates only the matching main-model pool catalog entry. New checkouts can resolve the bundled pool without a local catalog.

# External data

Set `WRONG_TURN_DATA` to the canonical data directory. The default is this directory. `catalog.local.json` assigns one physical path to each model/role pair. The catalog and all data remain untracked. Register existing files; do not copy them for every experiment.

Roles are `model`, `pool`, `test`, `training`, and `activations`. Test input is either a JSON list of exactly 1,000 records with `question` and `truth`, or the original plain-record pickle containing three integer operands per row. The shared reader verifies widths, sums, answer length, and source uniqueness including operand permutations. It does not create a second normalized copy. Training input contains `natural.h5`, `splits.json`, `identity.json`, `COMPLETE.json`, and `token_alignment.jsonl`, using the source-indexed schema validated by `baselines/probes.py`.

Store natural generations, correct controls, and A/B/C pairs under the model's mechanism directory. All derived cases keep their source identity. Keep natural-frequency screening separate from balanced mechanism cohorts and the correction test set. Old full-answer-correct cohorts do not satisfy the new prefix-correct sampling protocol merely by renaming them.

## Register existing server inputs

```bash
python scripts/organize_data.py --legacy-root "$LEGACY_REPOSITORY" --models-root "$MODELS_ROOT" --original-data-root "$ORIGINAL_DATASET_ROOT" --output outputs/data_check
```

The script uses the known source locations in `configs/legacy_inputs.json`. It registers model paths and validated test inputs in `catalog.local.json`, and records existing mechanism/training directories separately in `historical.local.json`. All these local records are ignored by Git. Equivalent test files are indexed as aliases; one canonical path is selected without consulting correction accuracy. Distinct valid test sets are reported as an unresolved conflict, never silently merged or substituted. Existing canonical entries cannot be replaced by a different file. Repeating the script is supported when inputs are unchanged.

This step copies or deletes no raw data, loads no model, and packages only catalog metadata and the audit report. A `registered` status certifies the input registration checks, not experimental completeness. Historical A/B/C files and activations remain unvalidated and are not automatically used as current mechanism or probe-training inputs.

The default new main-model mechanism directory is `qwen3_4b/mechanism/` under this data root; natural generation audits, correct controls, and A/B/C records share that location across run directories. Physical consolidation of historical duplicates, full split provenance verification, and the original-data generator remain pending. Do not delete historical data based on this candidate.

## Unified source index

Run `scripts/index_data.py --legacy-root "$LEGACY_REPOSITORY" --output outputs/data_index_v7` to build a CPU-only snapshot for the four currently active models. The existing catalog supplies frozen tests and the main-model pool. Known historical roots come from `configs/legacy_inputs.json`. Optional `--main-activations` adds a specific large HDF5 file for metadata inspection. Models are never loaded.

Each model gets one `sources.sqlite3` and `index.json` below `$WRONG_TURN_DATA/indexes/<output-directory-name>/<model>/`. The default data root is the ignored repository `data/` directory. The index stores one arithmetic source per operand-permutation equivalence class. `occurrences` points to every recognized raw record by file, location and question field; natural generations and A/B/C content remain in those original records. `pairs` links recognized original/counterfactual questions, and the overlap audit follows transitive links before comparing explicit train/validation/test roles. Pool membership is not itself a split collision. No historical dataset is promoted to an accepted release input.

`artifacts` records paths, sizes, modification times, parsing status, and SHA-256 for inspected text/question files. Byte-identical files are reported without deleting aliases. HDF5 inspection reads only names, shapes and dtypes; it does not hash or read tensor payloads, verify activation alignment, or certify training completeness. Unknown schemas and failed files remain open items. A malformed question file is rolled back as a whole so partially parsed rows cannot support a misleading isolation result.

Only top-level split arrays in `splits.json` and the registered frozen test have trusted split labels. Filenames, old protocol claims and generated answer correctness do not assign split labels. The database is a retrieval and audit index, not proof of complete split/cohort separation. `docs/figures.md` lists the required figure inputs and remaining connections.

The command refuses to overwrite an existing snapshot. `release_data_index.tar.gz` contains only the audit report and test log; raw questions, generated answers, SQLite indexes, weights and activations stay on the server. The report may contain filesystem paths and schema names. `indexed_with_open_items` means indexing finished, not that publication requirements passed.


## Prepare historical question splits

`scripts/prepare_training.py` handles the inspected legacy schema for Qwen3.5-4B and Qwen3.8-27B: `training_questions.json` stores 5,000 rows with `dataset_index`, while `split.json` stores integer lists of 4,000 training and 1,000 validation indices. The v7 general index did not interpret these integer lists, so zero split-collision counts were not an isolation certificate.

Preparation verifies index coverage and uniqueness, arithmetic, permutation-invariant test separation, and equality of historical and registered frozen test sets. It follows original/counterfactual families in the prior SQLite index and blocks observed family overlap between splits or overlap with historical records outside the training directory. It checks size and modification-time stability of indexed question files. This coverage remains limited to recognized records, not every historical experiment.

Successful preparation writes normalized `splits.json` and `provenance.json` under `data/prepared/<output-name>/<model>/`, or the corresponding external data root. Original files remain unchanged. No activations, probes, or `COMPLETE.json` are copied. Historical digit-restricted generations and the old next-state selection procedure are not accepted as features for the corrected implementation. A subsequent extractor must generate and verify new features before these directories can serve as training inputs.

```bash
python -B scripts/prepare_training.py --legacy-root "$LEGACY_REPOSITORY" --index-root "$PRIOR_INDEX_ROOT" --output outputs/training_data_v8
```

`release_training_data.tar.gz` contains only the metadata report and CPU test log. A blocked or failed model does not prevent inspection of the other model. Existing prepared splits are never overwritten.


## Fresh feature exporter check

`scripts/extract_training.py --model qwen35_4b --prepared "$PREPARED_QUESTION_DIRECTORY" --gpus 0,1,2,3 --output outputs/feature_check_v9` checks two prepared questions only. It verifies prepared-split provenance, selects one training and one validation question, and writes features under the ignored data root's `feature_checks/<output-name>/<model>/`. The extra state is captured after the last generated digit; target answers are never inserted into the model prefix.

The HDF5 layout follows the source-indexed training reader, with an embedding/decoder-input slot and all raw decoder-layer outputs at every position. Successful smoke export is not a complete training dataset and creates no `COMPLETE.json`. Invalid trajectories remain explicit failures rather than being silently removed from the source split. `release_feature_check.tar.gz` contains only the report and CPU test log; feature tensors stay on the server. A separate full-extraction acceptance step remains necessary after this small check passes.
