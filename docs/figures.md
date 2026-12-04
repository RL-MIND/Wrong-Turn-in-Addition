# Paper figure input map

The supplied paper is authoritative. This map identifies required inputs and implementation gaps; it is not a claim that historical figures reproduce the corrected protocol. Use one canonical data index per model, with raw records referenced by file and row. A figure must record its source manifest hash, model profile, position, cohort, analysis settings, and output paths before it is accepted for release.

| Figure | Content | Required inputs | Current release gap |
| --- | --- | --- | --- |
| 1 | Two-stage addition-error illustration | Paper example and stage definitions | Rebuild or retain a separately reviewed schematic |
| 2 | Matched A/B/C construction | Original question, natural trajectory, corrected digit, strict carry counterfactual | Connect schematic examples to validated matched records |
| 3 | Carry-sensitive control at position 1 | FE/CC manifests, activation patches and carry steering | Layer-margin and steering diagnostic plots exist in `mechanism/summary.py`; final panel layout and trend verification remain |
| 4 | Read-back localization at position 1 | Bidirectional A/B layer/component scans | Layer/component and head-scan diagnostic plots exist; connect validated summaries to the final paper layout |
| 5 | Lower/higher carry routing | Matched sources, carry potential, target-edge scores, head assignments | Consolidate routing plots and verify source/condition alignment |
| 6 | Downstream margin, entropy, geometry | Same A/B/C sources, next-digit margin, L34–L36 entropy, L36 local 5-NN ratio | Join endpoints on identical sources; integrate corrected paired geometry |
| 7 | Routing across positions 0, 3, 6, 9 | Position-specific manifests and routing measurements | Position 0 must retain its separate prompt-boundary treatment |
| 8 | Cross-model layerwise entropy | Matched branches, model layer profiles, native predictive logits | Consolidate cross-model diagnostic inputs and plotting |
| 9 | Qwen3-4B next-position UMAP | Matched hidden states and correct reference states | Pin projection inputs, preprocessing, parameters and seed |
| 10 | Cross-model manifold escape | Paired clean references, hidden states, cosine 5-NN distances | Connect tested geometry implementation to all figure inputs |
| 11 | Pre/post-read-back correctness separability | Source-disjoint labeled states and held-out probe predictions | Verify split identities and reproduce AUROC plotting |
| 12 | Cross-model carry-head localization | Held-out A/B patching and head scans | Consolidate model-specific scans and figure entry point |
| 13 | Qwen3.5 component scan at position 3 | Bidirectional A/B attention, MLP and recurrent component interventions | Integrate the component-level analysis and plotting |

`wrong_turn.mechanism.summary.plot_summary` draws the available main-model intervention and A/B/C endpoint diagnostics. `wrong_turn.plots.correction` separately draws complete correction-accuracy summaries. These routines do not reproduce every panel of Figures 1–13; use the README output table to locate the implemented diagnostics. Correction table inputs also need complete per-question results, fixed test-source identities, and method-specific provenance.

`scripts/index_data.py` builds the source/path inventory needed to connect these inputs. It does not validate historical cohort selection, regenerate model outputs, or certify a figure. Unsupported schemas, missing roots, activation-only metadata and explicit split collisions remain visible in its report. Qwen3-30B GPU validation is deferred at the user's request; it is excluded from the index command's default model list as well.
