# Validation candidate v1

The supplied 31-page paper is the specification. Its SHA-256 is `c6002c44164b1a7b3a526341837446b59c5eb6c6db0fbabba4be9df3299d547d`.

The returned server receipt passed on 2026-11-23. All 29 Python fingerprints matched candidate v1; the 13 CPU tests passed. The RTX 3090 check confirmed cache isolation, unchanged outputs under capture hooks, greedy cache/full-prefix token agreement, and prompt-boundary/interior identity reconstruction. The maximum head-score difference was 0.0625 and maximum entropy difference was approximately 0.00148928; comparisons used `atol=0.05, rtol=0.01`. These results are preserved in `docs/validation_qwen3_4b_v1.json` and are not claims of bitwise full-prefix equivalence or reproduction accuracy.

The subsequent data-management revision adds atomic canonical registration, direct JSON/pickle test readers, equivalent-input checks and centralized mechanism paths. Its 21 CPU tests include repeated end-to-end organization of synthetic inputs for all five profiles. Model adapters and correction policies are unchanged in this revision.

The data-registration server receipt confirms 11 entries with no invalid or conflicting frozen test candidates. Some alternate legacy paths and training directories were absent. Registration does not validate training activations or certify separation from historical mechanism cohorts.

The adapter-validation revision v3 passed 25 CPU tests. Its server check passed for Qwen3.5-4B on the PyTorch recurrent fallback: all nine native-state reconstruction errors were zero, innovation energies matched the state updates, and the largest cache/full-prefix entropy difference was approximately 0.01728773. Cached and full-prefix greedy tokens agreed for the synthetic question. This does not validate fused recurrent kernels or establish correction accuracy. Gemma stopped before its first forward because the loader inspected only text-subconfiguration dtype metadata; it was not a GPU arithmetic failure.

The precision and model-parallel revision has 33 CPU checks. It reads explicit checkpoint precision at both text and top levels, supports a uniform-weight-header fallback when no dtype is declared, and reports its selection. The runner can expose the full authorized GPU list to each sequential worker. The four-GPU server receipt passed for Qwen3.8-27B: nine native recurrent-state reconstruction errors were zero, the maximum cache/full-prefix entropy difference was 0.0245115757, and greedy tokens agreed. Its receipt is in `docs/validation_qwen38_27b_v4.json`. Gemma loaded successfully, but Gemma and Qwen3-30B failed the second candidate's entropy comparison (maximum errors 0.1536340714 and 0.1222592592). Their capture/cache identity checks passed up to that failure; later candidates and full decoding were not validated. The successful earlier Qwen3.5 receipt is preserved rather than relabeled as a test of the new loader revision.

## Changes requiring new evidence

| Paper requirement | Candidate implementation | Check |
| --- | --- | --- |
| Correct controls and C are correct through the target | `mechanism/sampling.py`, `mechanism/mining.py` | Suffix-error regression |
| DPCF preserves every non-target answer digit | `data.py`, `mechanism/sampling.py` | Arithmetic and source-group checks |
| Position 0 uses the prompt-boundary key | `mechanism/measurements.py` | Condition coverage; GPU identity audit |
| Three independent read-backs and selected cache adoption | `routing.py` | CPU cache audit; GPU replay comparison |
| Head and entropy tie rules in Appendix E.2 | `protocol.py` | Boundary, tie and disagreement cases |
| Next-state reads the greedy proposal once | `baselines/evaluate.py` | Forward-call and corrected-prefix regression |
| Paired local cosine 5-NN scale | `geometry.py` | Independent manual neighbor calculation |

Natural generation and intervention measurement share one main-model adapter. Candidate prompts tokenize the rendered chat template without adding a second set of special tokens. Existing numerical results are not evidence for changes to sampling, prompts, decoding or geometry.

## Server smoke check

Run in the existing model-compatible environment. The command loads Qwen3-4B twice in sequence: first for correction, then for the mechanism adapter. It uses one synthetic addition question, tests three candidate read-backs, compares cached greedy decoding with full-prefix replay, and checks native attention reconstruction at the prompt boundary and an interior position. It does not load the historical dataset or launch a full experiment.

```bash
python -B scripts/validate_release.py --gpu 0 --model-path /data/wenliuyuan/models/Qwen3-4B-Instruct-2507 --output validation_v1
```

The output directory must not exist. `release_validation.tar.gz` contains source fingerprints, installed versions, CPU test results and either the GPU evidence or an exception traceback. `cpu_passed_gpu_pending` means only CPU checks ran. `passed` means this small Qwen3-4B smoke check passed; it does not validate other model families or reproduce paper results.

## Cache diagnostics

Revision v5 adds a separate diagnostic mode for the unresolved Gemma and Qwen3-30B checks. It retains the original `atol=0.05, rtol=0.01` entropy gate, records all three candidates even when a comparison fails, and compares adapter outputs with an independent native cached forward. Native hidden-state outputs provide the layer trace; final-layer entropy uses native logits without applying normalization twice. A separate full-prefix comparison checks that the native hidden-state tuple agrees with the existing adapter projection.

The same fixed token prefix and candidates run first with the checkpoint's runtime attention backend, then with eager attention using Transformers' documented [runtime backend switch](https://huggingface.co/docs/transformers/en/main_classes/model#transformers.PreTrainedModel.set_attn_implementation). This switch is confined to the diagnostic subprocess. Checkpoint precision, correction policy, and production attention defaults are unchanged. Both variants record actual backend configuration and placement. No checkpoint or dataset is modified.

```bash
python -B scripts/validate_adapters.py --gpus 0,1,2,3 --model-parallel --models gemma3_4b,qwen3_30b --diagnose-cache --output outputs/cache_diagnostics_v5
```

The output directory must be new. `diagnostic_complete` means the requested evidence was collected; it does not mean original validation gates passed. Failed comparisons remain in the report. An incomplete variant sets the worker status to `failed`, and the coordinator still attempts the next model and packages both reports in `release_adapter_check.tar.gz`.

The v5 CPU suite has 38 checks. Added checks cover native final-logit entropy, preservation of numerical failures and later candidates, cache identity in the diagnostic fixture, and subprocess mode/status propagation. The v5 server diagnostic evidence is recorded in `docs/cache_diagnostics_v5.json`. All three candidates in each model had exactly matching adapter/native cached logits and entropy, identical caches, and exactly matching adapter/native full-prefix entropy. The SDPA cached and full-prefix correction decisions matched for both models. Original entropy gates still failed: maximum errors were 0.1536340714 for Gemma and 0.2036843300 for Qwen3-30B. These observations locate the measured discrepancy between the two native execution paths; they do not establish its numerical cause or general accuracy. The eager branch did not run because the diagnostic checker read the pre-load configuration object rather than the loaded attention modules. Overall v5 status remains failed.

Revision v6 fixes that diagnostic check by verifying every loaded text attention module and saving configurations before and after switching. It also completes the previously blocked default-backend generation checks on the same synthetic question: adapter greedy, independent native cached greedy, full-prefix greedy, and adapter correction. Differences and individual failures are retained without preventing later checks. The original smoke thresholds and production inference behavior remain unchanged. The v6 suite passed 42 CPU checks, including stale-versus-live configuration, partial switching, native cache/mask continuation through EOS, and generation failure retention. The latest v6 receipt (archive SHA-256 `91edfaa646de1881bf92e15471de2448e5e6b077eb2571d81fab91df965f014e`) completed Gemma diagnostics under SDPA and eager. Adapter/native cached outputs were exact for all three candidates in both backends; default-backend adapter, native-cached and full-prefix greedy sequences matched. The entropy gate still failed in both backends. Qwen3-30B stopped before inference due to insufficient memory; further GPU validation is deferred at the user's request. These facts do not certify full release validation.

## CPU data indexing revision v7

The active work now indexes source identities, raw-record locations, byte-identical text-file aliases, and explicit split collisions for four models without loading checkpoints. It uses permutation-invariant arithmetic identities and connected original/counterfactual families. A bad question file is rolled back atomically. HDF5 tensors remain untouched; only dataset shapes and dtypes are inspected. The report explicitly keeps unsupported schemas and unvalidated activation alignment as open items.

The 47 CPU tests include a real indexing/package entry-point fixture, transitive counterfactual leakage across splits, rollback after a malformed record, duplicate files, overwrite refusal, and metadata-only activation inspection. The server data index is pending. This is a retrieval/audit index, not completion of the original-data exporter, activation migration, or paper figure pipeline. `docs/figures.md` maps all 13 figure inputs and lists the remaining implementation work.

## Training question preparation revision v8

The v7 server index matched source fingerprints and passed 47 CPU tests. It indexed 138,225 main-model, 6,166 Qwen3.5, 23,428 Qwen3.8 and 16,401 Gemma sources, including historical material rather than accepted release cohorts. Calibration/screening files contain out-of-profile operands or answers. Neither integer-index training split was interpreted by v7; zero reported split collisions did not validate separation. The main HDF5 has 10,000 rows at position 0 but only 9,990 at the extra position, so it cannot be assumed complete for the current training reader.

Revision v8 prepares question splits for the two located historical supervised datasets. It preserves original indices, verifies frozen tests, and blocks observed permutation/counterfactual-family leakage and changed indexed question inputs. The CPU suite has 51 checks. The returned v8 server receipt matched source fingerprints and passed 51 CPU tests. Both Qwen3.5 and Qwen3.8 exported 4000/1000 question splits; frozen tests matched, and no overlap or changed files were found within the recognized historical-index coverage. Fresh activation extraction and complete historical exclusion coverage remain pending. Qwen3-30B GPU validation remains deferred.

## Feature exporter smoke revision v9

A two-question Qwen3.5 exporter check is the next gate. The new exporter captures raw decoder outputs plus the first decoder input on native full-prefix forwards, preserves generated-token prefixes, and reads back the final generated digit. It uses full-vocabulary greedy proposals. A non-digit proposal or early EOS stops that trajectory explicitly; no restricted-vocabulary replacement, fabricated continuation or successful completion marker is substituted. Failed exports retain `natural.partial.h5` for inspection; successful small exports still omit `COMPLETE.json` and are not training-ready.

The 55 CPU tests include final-digit read-back, native generated-prefix propagation, non-digit rejection, HDF5 sample/state alignment, hook cleanup and refusal to publish an incomplete feature file. Real-model exporter validation remains pending. The smoke command chooses the first prepared training question and the first prepared validation question without looking at model outputs. It does not run the 5,000-question extraction or train probes.

## Publication gates still open

- Test all five real-model adapters and resolve any version-specific failures.
- Finish the original-data exporter and source-disjoint training, validation, test and mechanism catalog; migrate historical references without duplicating data.
- Complete mechanism discovery/held-out separation, cross-model analyses, and the paper's figure-to-input mapping and plot entry points.
- Validate the corrected geometry pipeline against its paired reference inputs.
- Pin working environments and review outputs from the final protocols before publishing results.

The candidate is intentionally separate from the existing server repository. Repository initialization happens on the server; this delivery includes no commit or push operation.


## Publication preparation v10

The user authorized inclusion of the original main-model candidate pool and publication to THA-NJU/Wrong-Turn-in-Addition. This specific PKL is the sole binary-data exception in the Git allowlist. Its SHA-256 and question geometry must match the prior server receipt. The pool is installed and Git operations are performed on the Linux server only. The helper checks every release-file fingerprint and rejects unexpected tracked files before staging; publishing uses an ordinary non-force push and verifies the remote main commit afterward. CPU coverage now includes verified idempotent copy, refusal to overwrite differing data, catalog relocation preserving other entries, and fresh-checkout pool resolution (58 tests total).

Publishing this candidate does not certify remaining experimental or figure pipelines. Model validation and feature-export limitations documented above remain in effect.
