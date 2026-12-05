> Study stopped by the user. This report is an interim snapshot from before full DeBERTa/nested results were added. Use all_runs_summary.csv and interruption_status.json for the complete current status. No Phase3 final selection, candidate ZIP, or executed Phase3 notebook exists.

# Phase 3 — measured sequential study

The primary target is the mean of five binary class-macro F1 scores, fixed culture order Ethiopia, India, Italy, Nigeria, Russia. Annotation targets do not describe universal national opinions.

## Protocol and source status

The manifest was frozen before Phase 3 fitting: `07e21a0334a4189c47e4ea3327d3679c614e809b1d140b2ae173af75ce4df010`. All comparisons reuse the identical five near-duplicate-group-preserving folds over799 texts from Phase2. CV means below are mean fold scores; per-culture columns use the same aggregation. Pooled OOF scores and slices are separately labeled. These are selection diagnostics. The201-row holdout was inspected in earlier work and is historical only. Test inputs are used only after frozen selection for inference.

One global maximum-mean ranking, zero complexity tolerance, exact-tie complexity ordering applied once. No hierarchical one-SE filtering. Original, fixed earlier MiniLM and earlier selected hybrid are eligible references; every new registered seed42 configuration is eligible. Highest measured configuration and retained configuration are recorded explicitly. No thresholds, lexical features or embedding checkpoints were searched outside the manifest. Neural encoder LR2e-5, head LR1e-4, AdamW, effective batch16, microbatch4, up to5 epochs, weight decay0.01, warmup10%, clip1, float32 and threshold0.5. Stop groups are split inside each fitting fold; the lowest internal-stop BCE chooses epochs, followed by a fresh fit using the whole fitting partition. No outer-fold early stopping. Final epochs are rounded median selected epochs. Frozen control includes the trainable official ContextPooler and classifier; encoder dropout remains on during training in every adaptation.

Full nested architecture selection was not executed: single shared-memory device, at least fivefold added neural cost. No unbiased selection-procedure estimate is claimed. Existing folds and all labeled data informed earlier hypotheses. Group bootstrap intervals are descriptive after selection, conditional on saved predictions, with1000 group resamples within fold; overlapping training sets and multiple comparisons limit their interpretation.

Public competition metadata, assignment/rubric, input description and pinned model cards were read. Exact revisions/licenses are in `sources/` and the manifest. Qwen uses official last-nonpadding pooling and L2 normalization, original text, no instruction,1024dimensions. Hybrid concatenates a unit-normalized complete original lexical block with alpha times the unit semantic block, using sparse matrices; alpha1 is equal block norm. Fit vectorizers use only each fitting fold. Qwen normalization contains no learned fitting statistics. DeBERTa's public pretraining heads are discarded; pooler/classifier are freshly initialized identically at each seed. Both checkpoints use broad pretraining corpora: exact assignment overlap is unknown and was not searched. No additional downstream labeled data, external model API, test-dependent class balance or leaderboard tuning.

Owner permission for pretrained models is documented; independent competition-specific external-model and AI-assistance policy remains unverified. Official notebook contents still require sign-in, a direct authorized dataset download URL and official scoring-code parity are unavailable. Full Grok independent review was not supplied; semantic-category review claims are motivation rather than verified annotations.

## Main comparison (CV selection scores)

| config_id | adaptation | trainable_parameters | mean_cv_f1 | Ethiopia | India | Italy | Nigeria | Russia | runtime_seconds |
|---|---|---|---|---|---|---|---|---|---|
| qwen-hybrid-C0.3-a1 | none | 81193 | 0.686886 | 0.683099 | 0.706010 | 0.699840 | 0.658676 | 0.686805 | 0.841886 |
| qwen-semantic-C1-a1 | none | 5125 | 0.682208 | 0.644122 | 0.710188 | 0.699018 | 0.675276 | 0.682438 | 0.414293 |
| hybrid-w-original-C0.1-a1 | none | 15224 | 0.651096 | 0.630452 | 0.670061 | 0.657626 | 0.637441 | 0.659900 | 0.263449 |
| lexical-wc-original-C1-a1 | none | 76073 | 0.647095 | 0.653135 | 0.656764 | 0.651584 | 0.638792 | 0.635199 | 0.484381 |
| semantic-wc-original-C0.3-a1 | none | 1925 | 0.636448 | 0.619120 | 0.659190 | 0.647735 | 0.611398 | 0.644796 | 0.199345 |
| deberta-last2-five-seed42 | last2 | 14770181 | 0.567612 | 0.587178 | 0.557338 | 0.592574 | 0.472467 | 0.628501 | 304.234305 |
| deberta-frozen-five-seed42 | frozen | 594437 | 0.368385 | 0.336358 | 0.376862 | 0.411462 | 0.355733 | 0.361510 | 188.936615 |

Classical parameter counts average fitted coefficient/intercept counts over folds; neural counts include pooler/classifier. All configurations, including negative findings and seed repeats, are retained in `experiment_results.csv`. Embedding encoding is a one-time cost outside the linear-fit timing: see `cache/embeddings/*.json`. Ensemble combination timing excludes parent fits; both parent costs apply. Neural runtime includes stopping/refit training and inference, plus checkpoint management. Apple driver memory is sampled, not mislabeled as peak VRAM. CUDA peak memory is recorded only on CUDA. Original reference timings came from Phase2 CPU execution and are not matched hardware benchmarks.

## Backbone-matched adaptation ablation

| config_id | trainable_parameters | mean_train_f1 | mean_cv_f1 | generalization_gap | runtime_seconds |
|---|---|---|---|---|---|
| deberta-last2-five-seed42 | 14770181 | 0.604345 | 0.567612 | 0.036733 | 304.234305 |
| deberta-frozen-five-seed42 | 594437 | 0.376723 | 0.368385 | 0.008338 | 188.936615 |

The frozen control only received the registered short budget. A poor frozen-head score does not establish an optimized frozen representation ceiling. Partial/full differences reflect matched fixed optimization settings and internal epoch selection, not independently optimal learning rates. Culture conditioning expands each original text to five country-text sequences after splitting original groups; derived views are not independent samples. It uses identical full adaptation settings, but fivefold sequence expansion changes steps, tokens and compute; `neural_compute_comparison.csv`, `fold_metrics.csv` and `training_curves/` expose actual budgets. This is not a matched optimizer-step comparison, so any culture-conditioning gain is confounded with its larger training budget and cannot establish that the country input alone supplies the improvement.

## Research answers

1. Stronger frozen vs MiniLM: 0.682208 vs 0.636448. Point improvement; both use fixed folds and independently selected C.

2. Stronger frozen vs original TF-IDF: 0.682208 vs 0.647095.

3. Hybrid complementarity: best hybrid 0.686886, stronger frozen 0.682208; paired diagnostics distinguish corrected and introduced errors. Small differences remain selection-dependent.

4. Partial vs frozen: 0.567612 vs 0.368385; delta +0.199226.

5. Full vs partial: Not fully evaluated; no effectiveness conclusion.

6. Culture conditioning vs five outputs: Not fully evaluated; no effectiveness conclusion.

7. Final selection pending.

8. Ensemble: Not fully evaluated.

9. Fold and seed consistency: {}. Fold SD is descriptive and overlapping training sets prevent treating folds as independent replications.

10. Retain: Selection pending.

11. Candidate export: Pending.

## Restricted nested procedure diagnostic

Restricted frozen-family nested diagnostic has not completed; no result is inferred.

## Historical 201-row holdout

No final historical evaluation completed.

These values cannot reopen selection. Supplied assignment hidden-test references: baseline-mbert0.6627 (public metadata describes ModernBERT-base), baseline-llm0.4400 and baseline-ones0.3333. They are separate evaluations. Owner-reported Phase1 CodaBench score0.658505219039076 lacks verified ID/link/screenshot. No new hidden-test score or upload is claimed. A local CV score above0.6627 cannot establish outperformance on the competition test.

## Diagnostics, negative findings and interpretation

`configurations/*.json` contains per-class precision/recall/F1, confusion counts, exact match, Hamming loss, confidence histograms, disagreement diversity and label-count/length/unanimity slices. `paired_diagnostics/` provides corrected/introduced/both-correct/both-wrong label transitions, culture breakdowns, fold deltas and descriptive uncertainty. Representative examples are selected by stable original row ID after evaluation, saved locally, never used for selection. Implicit toxicity, explicit hostility and lexical-shortcut categories lack independent manual annotations; no causal or semantic-recognition conclusion follows from slice scores alone. A disputed-only gain does not establish a better overall classifier.

The manifest forbids post-result backbone replacement, threshold tuning, new LR grids, hand-built cultural rules or expanded lexical searches. Absence of improvement is retained. Seed repeats test only the preregistered best neural architecture; no best-seed selection. Different hardware/software can change floating point results: deterministic algorithms are requested with warnings, not a promise of bitwise portability.

## Reproduction and deliverables

Use the separate Phase3 lock file and commands below from the repository root. Actual platform and version information: `environment.json`; dependency check and tests: `pip_check.log`, `tests_final.log`. Public checkpoint downloads are pinned, resumable and limited to weights/tokenizer/config. Set `PHASE3_CHECKPOINT_CACHE` to reuse an existing weight cache and `HF_HUB_OFFLINE=1` after download. Requires roughly2GB public checkpoint storage, plus one active optimizer/model checkpoint and embedding caches;24GiB shared memory was available locally. CUDA dispatch exists but has not been tested here. No paid compute was used.

```bash
python -m pip install -r requirements-phase3.lock.txt
python -m pytest -q
PYTHONPATH=src python -m toxicity.phase3 --stage all
```

Initialize a new study by retrieving public model metadata and running `scripts/init_phase3.py`; the current immutable manifest and exact split are authoritative for replay. `assignment3_phase3.ipynb` embeds code, tests, protocol and historical evidence, supports explicit manual data paths, and executes in an isolated reproduction directory. Its actual run status is separately logged; a cached verification must not be described as fresh retraining. Direct dataset download remains a documented manual authenticated-acquisition fallback. Student review, understanding and course-required assistance disclosure remain necessary. Final course template and competition evidence are outstanding.

Prior studies, examples and ZIPs remain byte-preserved. A separate Phase3 candidate is generated only when its registered export criterion holds; see `submission_verification.json`. The ZIP is reopened and checked for exactly one flat CSV, exact columns,1000unchanged test strings/order and five binary integers. No automatic upload.
