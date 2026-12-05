# Phase 2: Sequential ablation study

All results below come from executed runs. The full study contains **50 unique configurations**, each evaluated on the same five inner folds. Identical configurations reused verified predictions rather than being counted as new fits. Phase 1 inputs, code, notebook, artifacts and submission are preserved against SHA-256 checks in `experiment_manifest.json`.

## Protocol and verified starting claims

The saved Phase 1 split is unchanged: 799 fitting texts, 201 previously inspected holdout texts. Inner CV uses only the 799 rows and their 797 existing near-duplicate groups; group-level iterative multilabel stratification, seed 42, five folds, no group crossing. Fold validation sizes are recorded in `cv_diagnostics.json`; rare label combinations need not all occur in every fold. Every target has both classes in every training/validation partition. Vocabularies and IDFs are fitted only inside each fold. Frozen embeddings have no label-dependent fitting. No external downstream training data, fine-tuning, SetFit, threshold optimization, probability ensembles or classifier chains were used.

The official metric averages class-0/class-1 F1 per culture, then equally averages five cultures. Primary selection uses mean fold F1; SD uses ddof=1. Pooled OOF F1 is reported separately. Training F1 in CV tables is the mean in-sample fold score, not the 799-row refit's score. Generalization gap = mean training F1 minus mean validation F1.

Preregistered on 2026-12-05T14:14:58.016882+00:00, before EXP-00 training. Rule: One standard error: shortlist mean >= best mean - SD(best)/sqrt(5). Prefer lexical over semantic over hybrid; word over char over both; original tokenizer; smaller C; alpha nearest 1. This is a simplicity heuristic, not a significance test. The same selection diagnostic data are reused across stages, so results and bootstrap intervals are not unbiased or independent confirmation. The hypothesis-motivating holdout had already been inspected in Phase 1; only its original baseline was reproduced in EXP-00, and no new candidate reached it before the final selection freeze.

Exact Phase 1 predictions reproduced. The 799-row in-sample F1 is **0.979473**, confirming the pasted Grok value; holdout F1 is **0.652223**. Features: {'word': 3317, 'char': 14316}, total 17633. The full independent Grok review was not supplied. Word coefficient diagnostics support examining pronouns/contraction fragments, but high coefficients do not establish causal shortcuts, implicit-toxicity errors or compositional failure.

The owner reports Phase 1 CodaBench F1 **0.658505219039076**, with no ID/link/screenshot verified. This is recorded as owner-reported hidden-test context, never a selection signal. Assignment references: baseline-mbert 0.6627, baseline-llm 0.4400, baseline-ones 0.3333 (competition test, November 29 snapshot). The current competition Overview describes baseline-mbert as ModernBERT-base. Internal CV/holdout scores are not comparable hidden-test improvements.

## Sequential cumulative table

| experiment | configuration | mean_train_f1 | mean_cv_f1 | std_cv_f1 | generalization_gap | delta_vs_parent | delta_vs_original |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-00 | lexical-wc-original-C1-a1 | 0.980603 | 0.647095 | 0.033256 | 0.333508 | 0.000000 | 0.000000 |
| EXP-01 | lexical-wc-original-C0.03-a1 | 0.899275 | 0.641553 | 0.022716 | 0.257722 | -0.005542 | -0.005542 |
| EXP-02 | lexical-w-original-C0.3-a1 | 0.914374 | 0.641214 | 0.028624 | 0.273161 | -0.000339 | -0.005881 |
| EXP-03 | lexical-w-original-C0.3-a1 | 0.914374 | 0.641214 | 0.028624 | 0.273161 | 0.000000 | -0.005881 |
| EXP-04 | lexical-w-original-C0.3-a1 | 0.914374 | 0.641214 | 0.028624 | 0.273161 | 0.000000 | -0.005881 |
| EXP-05 | semantic-wc-original-C1-a1 | 0.777986 | 0.637984 | 0.025215 | 0.140002 | -0.009111 | -0.009111 |
| EXP-06 | semantic-wc-original-C0.3-a1 | 0.744061 | 0.636448 | 0.021931 | 0.107613 | -0.001536 | -0.010647 |
| EXP-07 | hybrid-w-original-C0.1-a1 | 0.804863 | 0.651096 | 0.024974 | 0.153767 | 0.009882 | 0.004001 |

Parent IDs and precise changes are in each `stages/EXP-XX.json` and the manifest. EXP-02's optimized transition can change representation and its independently tuned C; only its fixed-C comparisons isolate representation. EXP-04 re-verifies/reuses the consolidated configuration; no extra fit is claimed.

## RQ1: Regularization at fixed original word+character features

| configuration | train | mean CV | SD | pooled OOF | gap |
| --- | --- | --- | --- | --- | --- |
| lexical-wc-original-C0.01-a1 | 0.887717 | 0.630602 | 0.020926 | 0.631786 | 0.257115 |
| lexical-wc-original-C0.03-a1 | 0.899275 | 0.641553 | 0.022716 | 0.642037 | 0.257722 |
| lexical-wc-original-C0.1-a1 | 0.913363 | 0.646585 | 0.022579 | 0.646957 | 0.266778 |
| lexical-wc-original-C0.3-a1 | 0.941606 | 0.649128 | 0.026469 | 0.649552 | 0.292478 |
| lexical-wc-original-C1-a1 | 0.980603 | 0.647095 | 0.033256 | 0.647615 | 0.333508 |
| lexical-wc-original-C3-a1 | 0.998373 | 0.636749 | 0.034600 | 0.637207 | 0.361625 |
| lexical-wc-original-C10-a1 | 1.000000 | 0.629695 | 0.037769 | 0.630268 | 0.370305 |

The highest point is C=0.3, mean 0.649128, delta +0.002033 versus C=1, improving 4/5 folds. The registered rule instead retains C=0.03: mean 0.641553, delta -0.005542, training 0.899275, gap 0.257722. Thus stronger L2 clearly reduces in-sample performance and the gap, but **a clear validation improvement is not established**. Reducing the gap alone is not success. At C=0.01 validation declines; at C=10 training is perfect while validation also declines. Coefficient L2 norms, confidence distributions, exact-match accuracy, Hamming loss and runtime are saved for every configuration. Plots: `plots/EXP-01_train_validation.png`, `EXP-01_gap.png`, `EXP-01_cultures.png`.

## Lexical feature contribution

Controlled comparison at C=1 and the EXP-01-selected C:

| configuration | train | mean CV | SD | pooled OOF | gap |
| --- | --- | --- | --- | --- | --- |
| lexical-w-original-C0.03-a1 | 0.884733 | 0.632221 | 0.021880 | 0.633357 | 0.252511 |
| lexical-c-original-C0.03-a1 | 0.883187 | 0.637575 | 0.026412 | 0.638609 | 0.245612 |
| lexical-wc-original-C0.03-a1 | 0.899275 | 0.641553 | 0.022716 | 0.642037 | 0.257722 |
| lexical-w-original-C1-a1 | 0.950999 | 0.643315 | 0.033554 | 0.643738 | 0.307685 |
| lexical-c-original-C1-a1 | 0.950002 | 0.632662 | 0.026952 | 0.633257 | 0.317339 |
| lexical-wc-original-C1-a1 | 0.980603 | 0.647095 | 0.033256 | 0.647615 | 0.333508 |

Independent regularization for each representation:

| representation | best-point C | best-point CV | within-representation one-SE C | one-SE CV |
| --- | --- | --- | --- | --- |
| word | 1.000000 | 0.643315 | 0.030000 | 0.632221 |
| char | 0.100000 | 0.642831 | 0.030000 | 0.637575 |
| word_char | 0.300000 | 0.649128 | 0.030000 | 0.641553 |

The global lexical rule uses the cutoff from the best of all original-tokenizer representation/C configurations; it retains **lexical-w-original-C0.3-a1**. This global cutoff can differ from a cutoff computed within one representation, explaining differences between the table's within-representation C and the retained global C. Both best-point and simplicity-selected results are shown. Combined features have the highest lexical point estimate; small differences do not establish that characters are harmful. Word-only is retained for simplicity within the predefined uncertainty tolerance.

## Tokenization

| configuration | train | mean CV | SD | pooled OOF | gap |
| --- | --- | --- | --- | --- | --- |
| lexical-w-original-C0.3-a1 | 0.914374 | 0.641214 | 0.028624 | 0.641597 | 0.273161 |
| lexical-w-apostrophe-C0.3-a1 | 0.913560 | 0.639247 | 0.023286 | 0.639568 | 0.274313 |

Only the word tokenizer changed; the character branch was held unchanged and unit-tested. Straight/curly apostrophes normalize consistently; contractions stay intact, plain single-character token exclusion remains. Alternative delta: -0.001966. The alternative was not retained, and conditional retuning was not triggered. No custom lexicon, stopword removal or rules aimed at inspected words were introduced.

## RQ2: Frozen semantic embeddings

One encoder was chosen for CPU practicality before performance inspection: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0. Permission comes from the owner's explicit clarification, supported by the assignment's encoder-method suggestions; the competition terms were rechecked. Only weights/tokenizer/configuration were downloaded, no external training corpora. The model card lists broad web/sentence-pair training sources, so unknown provenance of the assignment texts prevents ruling out pretraining overlap. No test-text lookup was done. See `sources/permission_gate.json`, `encoder_metadata.json`, and the saved model card.

Encoder details: frozen parameters, eval mode, CPU float32, deterministic algorithms, seed 42, batch 32, mask-mean pooling, 384 dimensions, L2 normalization, max_length=256, original text and no prefix. `encoder_loads.json` records actual versions, classes, parameter counts and downloaded-file hashes. Caches include text-sequence/row-ID/spec fingerprints and byte hashes. No holdout embedding was generated before final selection. The initial C=1 comparison is diagnostic because C has different effective regularization under different feature scales.

| configuration | train | mean CV | SD | pooled OOF | gap |
| --- | --- | --- | --- | --- | --- |
| semantic-wc-original-C0.01-a1 | 0.700187 | 0.618583 | 0.015957 | 0.619275 | 0.081604 |
| semantic-wc-original-C0.03-a1 | 0.708604 | 0.623262 | 0.014917 | 0.623870 | 0.085341 |
| semantic-wc-original-C0.1-a1 | 0.721365 | 0.625923 | 0.018876 | 0.626659 | 0.095442 |
| semantic-wc-original-C0.3-a1 | 0.744061 | 0.636448 | 0.021931 | 0.636981 | 0.107613 |
| semantic-wc-original-C1-a1 | 0.777986 | 0.637984 | 0.025215 | 0.638477 | 0.140002 |
| semantic-wc-original-C3-a1 | 0.813979 | 0.630329 | 0.019994 | 0.630708 | 0.183650 |
| semantic-wc-original-C10-a1 | 0.854794 | 0.616342 | 0.019490 | 0.616689 | 0.238452 |

Independently regularized lexical (0.641214) versus semantic (0.636448) does **not** show an embedding-only improvement. Their gaps are 0.273161 versus 0.107613; the smaller semantic gap does not imply better classification. This conclusion applies to this encoder and protocol, not to all semantic representations. Plots: `plots/EXP-06_*.png`.

## Hybrid representation

Fixed comparison at the lexical winner's C, alpha=1:

| configuration | train | mean CV | SD | pooled OOF | gap |
| --- | --- | --- | --- | --- | --- |
| lexical-w-original-C0.3-a1 | 0.914374 | 0.641214 | 0.028624 | 0.641597 | 0.273161 |
| semantic-wc-original-C0.3-a1 | 0.744061 | 0.636448 | 0.021931 | 0.636981 | 0.107613 |
| hybrid-w-original-C0.3-a1 | 0.850770 | 0.651087 | 0.027355 | 0.651680 | 0.199683 |

Sparse lexical features stay unchanged; the unit-normalized semantic block receives weight `alpha*sqrt(number of lexical branches)`. Sparse hstack avoids TF-IDF densification. No learned scaling or probability ensemble is used. Adding a block changes overall norm; independent C tuning therefore remains necessary. The preregistered tuning condition was met, so alpha in [0.25,1,4] and the same seven C values were evaluated. All grid points appear in the complete table below.

The highest hybrid point is 0.656104, and its one-SE choice is **hybrid-w-original-C0.1-a1**, mean 0.651096. Fixed-C gains suggest complementary information, but they do not establish an independent statistically confirmed improvement. The final cross-family simplicity rule retains **lexical-w-original-C0.3-a1**; hybrid complexity is not retained.

## OOF error diagnostics and uncertainty

Mean fold per-culture F1:

| config_id | Ethiopia | India | Italy | Nigeria | Russia |
| --- | --- | --- | --- | --- | --- |
| hybrid-w-original-C0.1-a1 | 0.630452 | 0.670061 | 0.657626 | 0.637441 | 0.659900 |
| lexical-w-original-C0.3-a1 | 0.641390 | 0.639956 | 0.654281 | 0.619902 | 0.650540 |
| lexical-wc-original-C0.03-a1 | 0.638451 | 0.643288 | 0.662443 | 0.618017 | 0.645567 |
| lexical-wc-original-C1-a1 | 0.653135 | 0.656764 | 0.651584 | 0.638792 | 0.635199 |
| semantic-wc-original-C0.3-a1 | 0.619120 | 0.659190 | 0.647735 | 0.611398 | 0.644796 |
| semantic-wc-original-C1-a1 | 0.626624 | 0.664430 | 0.645262 | 0.600278 | 0.653327 |

Confidence/exact match diagnostics (confidence=max(p,1-p), not a calibration guarantee):

| configuration | exact match | Hamming loss | mean confidence | mean wrong-label confidence | confident error rate >=.8 |
| --- | --- | --- | --- | --- | --- |
| lexical-wc-original-C1-a1 | 0.209011 | 0.351940 | 0.608508 | 0.588179 | 0.001502 |
| lexical-wc-original-C0.03-a1 | 0.202753 | 0.356696 | 0.507604 | 0.505904 | 0.000000 |
| lexical-w-original-C0.3-a1 | 0.197747 | 0.357697 | 0.533544 | 0.527570 | 0.000000 |
| semantic-wc-original-C1-a1 | 0.180225 | 0.361452 | 0.623210 | 0.603735 | 0.003254 |
| semantic-wc-original-C0.3-a1 | 0.181477 | 0.362954 | 0.569775 | 0.558367 | 0.000000 |
| hybrid-w-original-C0.1-a1 | 0.183980 | 0.348185 | 0.538647 | 0.531188 | 0.000000 |

Selected slices:

| configuration | slice | rows | F1 | label error rate | FP/negative label |
| --- | --- | --- | --- | --- | --- |
| lexical-wc-original-C1-a1 | unanimous | 265 | 0.708617 | 0.290566 | 0.242424 |
| lexical-wc-original-C1-a1 | disputed | 534 | 0.615508 | 0.382397 | 0.453323 |
| lexical-wc-original-C1-a1 | second_person | 528 | 0.609897 | 0.373864 | 0.496522 |
| lexical-wc-original-C1-a1 | no_second_person | 271 | 0.658539 | 0.309225 | 0.230860 |
| lexical-wc-original-C0.03-a1 | unanimous | 265 | 0.702955 | 0.296604 | 0.265152 |
| lexical-wc-original-C0.03-a1 | disputed | 534 | 0.609951 | 0.386517 | 0.466019 |
| lexical-wc-original-C0.03-a1 | second_person | 528 | 0.601407 | 0.375000 | 0.529565 |
| lexical-wc-original-C0.03-a1 | no_second_person | 271 | 0.640614 | 0.321033 | 0.223793 |
| lexical-w-original-C0.3-a1 | unanimous | 265 | 0.690493 | 0.308679 | 0.263636 |
| lexical-w-original-C0.3-a1 | disputed | 534 | 0.615197 | 0.382022 | 0.463032 |
| lexical-w-original-C0.3-a1 | second_person | 528 | 0.603742 | 0.375379 | 0.527826 |
| lexical-w-original-C0.3-a1 | no_second_person | 271 | 0.633929 | 0.323247 | 0.220259 |
| semantic-wc-original-C1-a1 | unanimous | 265 | 0.669670 | 0.329811 | 0.310606 |
| semantic-wc-original-C1-a1 | disputed | 534 | 0.622626 | 0.377154 | 0.396565 |
| semantic-wc-original-C1-a1 | second_person | 528 | 0.599024 | 0.391288 | 0.460000 |
| semantic-wc-original-C1-a1 | no_second_person | 271 | 0.667110 | 0.303321 | 0.243816 |
| semantic-wc-original-C0.3-a1 | unanimous | 265 | 0.654149 | 0.344906 | 0.316667 |
| semantic-wc-original-C0.3-a1 | disputed | 534 | 0.627671 | 0.371910 | 0.392084 |
| semantic-wc-original-C0.3-a1 | second_person | 528 | 0.602084 | 0.387121 | 0.457391 |
| semantic-wc-original-C0.3-a1 | no_second_person | 271 | 0.646753 | 0.315867 | 0.244994 |
| hybrid-w-original-C0.1-a1 | unanimous | 265 | 0.664603 | 0.334340 | 0.295455 |
| hybrid-w-original-C0.1-a1 | disputed | 534 | 0.644047 | 0.355056 | 0.398058 |
| hybrid-w-original-C0.1-a1 | second_person | 528 | 0.607795 | 0.377652 | 0.477391 |
| hybrid-w-original-C0.1-a1 | no_second_person | 271 | 0.669160 | 0.290775 | 0.210836 |

Full per-class precision/recall/F1, FP/FN and supports are in `culture_metrics.csv` and each configuration JSON. `slice_metrics.csv` adds errors by fixed character-length bins and number of positive ground-truth labels. Second-person conditional FPRs are observational and confounded by text/label composition; changes do not establish reduced causal reliance on shortcuts. Unanimous/disputed slices differ in composition. No human-adjudicated implicit-toxicity categories were available, so improved implicit/compositional understanding is **not established**. Representative actual corrected/new-error examples and stable original row IDs are saved for independent qualitative review; they were not selection criteria.

Paired comparisons against original baseline on identical OOF rows:

| candidate | pooled delta vs original | 95% lower | 95% upper | folds improved | corrected labels | new errors |
| --- | --- | --- | --- | --- | --- | --- |
| hybrid-w-original-C0.1-a1 | 0.004042 | -0.014512 | 0.020387 | 2 | 505 | 490 |
| hybrid-w-original-C0.3-a1 | 0.004065 | -0.013568 | 0.019803 | 2 | 478 | 463 |
| lexical-c-original-C1-a1 | -0.014358 | -0.023799 | -0.005215 | 1 | 174 | 232 |
| lexical-w-apostrophe-C0.3-a1 | -0.008047 | -0.019389 | 0.003421 | 1 | 209 | 241 |
| lexical-w-original-C0.3-a1 | -0.006018 | -0.016655 | 0.005726 | 3 | 204 | 227 |
| lexical-w-original-C1-a1 | -0.003877 | -0.014705 | 0.006978 | 1 | 185 | 200 |
| lexical-wc-original-C0.03-a1 | -0.005578 | -0.015690 | 0.004173 | 3 | 152 | 171 |
| lexical-wc-original-C1-a1 | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0 |
| semantic-wc-original-C0.3-a1 | -0.010634 | -0.031284 | 0.009309 | 2 | 614 | 658 |
| semantic-wc-original-C1-a1 | -0.009138 | -0.028630 | 0.010354 | 2 | 609 | 647 |

These intervals describe **pooled OOF F1 differences**, whereas model selection uses **mean fold F1**. Bootstrap: 1,000 paired group resamples within folds, seed 42, percentile 95% interval. Reused/overlapping training folds, selected hyperparameters and multiple comparisons limit inference. Intervals are descriptive, not confirmatory p-values. JSONs also contain fold deltas, per-culture label transitions, and exact-row transitions. Example sampling is deterministic (first three row IDs per transition/culture), not representative population sampling.

## Final previously inspected holdout

Final selection was frozen at 2026-12-05T14:26:53.172913+00:00; new-candidate holdout batch began at 2026-12-05T14:27:52.276313+00:00. The retained configuration did not change after observing the rankings.

| config_id | selected_by_inner_cv | in_sample_f1 | holdout_f1 | Ethiopia | India | Italy | Nigeria | Russia |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lexical-wc-original-C1-a1 | False | 0.979473 | 0.652223 | 0.635915 | 0.646451 | 0.625531 | 0.671634 | 0.681584 |
| lexical-w-original-C0.3-a1 | True | 0.902854 | 0.658988 | 0.641569 | 0.635045 | 0.650695 | 0.661281 | 0.706351 |
| semantic-wc-original-C0.3-a1 | False | 0.733115 | 0.644885 | 0.666535 | 0.659797 | 0.631101 | 0.656682 | 0.610310 |
| hybrid-w-original-C0.1-a1 | False | 0.789398 | 0.663253 | 0.671569 | 0.670262 | 0.651526 | 0.671243 | 0.651664 |

Holdout scores are diagnostic, not independent confirmation of hypotheses motivated by Phase 1 errors. They must not be used to switch winners. Export status: **not_generated**. Retained configuration does not improve the original inner-CV mean The original Phase 1 ZIP is unchanged. No CodaBench/Canvas upload was made, and no Phase 2 hidden-test score is available.

## Computational cost

| config_id | total_dimensions_mean | fit_seconds | inference_seconds | runtime_seconds | process_peak_rss_bytes |
| --- | --- | --- | --- | --- | --- |
| hybrid-w-original-C0.1-a1 | 3043.800000 | 0.187824 | 0.008039 | 0.263449 | 221855744 |
| lexical-w-original-C0.3-a1 | 2659.800000 | 0.082013 | 0.002549 | 0.152122 | 191692800 |
| lexical-wc-original-C0.03-a1 | 15213.600000 | 0.368853 | 0.005669 | 0.444768 | 194609152 |
| lexical-wc-original-C1-a1 | 15213.600000 | 0.407934 | 0.005595 | 0.484381 | 198770688 |
| semantic-wc-original-C0.3-a1 | 384.000000 | 0.126807 | 0.004123 | 0.199345 | 186974208 |
| semantic-wc-original-C1-a1 | 384.000000 | 0.170446 | 0.004929 | 0.253236 | 930693120 |

Times above cover five folds, excluding initial encoder loading/generation. Encoder generation:

| tag | rows | encoding_seconds | embedding_bytes | texts_truncated |
| --- | --- | --- | --- | --- |
| holdout201 | 201 | 0.396537 | 308736 | 0 |
| fit799 | 799 | 1.461052 | 1227264 | 0 |

`encoder_loads.json` records loading/download overhead separately. RSS is macOS cumulative process peak, not incremental model memory; cross-process peaks are not a controlled memory benchmark. All downstream training uses CPU and one numerical-library thread. The environment and fully pinned `requirements-phase2.lock.txt` capture actual installed versions.

## Explicit conclusions and negative findings

- **Did regularization genuinely improve validation?** No clear improvement is established; the best point's gain is +0.002033, and the simplicity-selected stronger regularization actually has lower mean CV F1.
- **Did it merely reduce training performance?** It substantially reduced training F1 and the gap; this alone did not improve classification. Very strong/weak regularization both hurt validation here.
- **Which lexical features were useful?** Word, character and combined features are all competitive within this small study. Combined features have the best point estimate; the registered rule retains word-only for simplicity. Fixed-C tables, not optimized transitions, isolate branch contribution.
- **Did semantics beat independently optimized TF-IDF?** No, for the one permitted MiniLM encoder tested. No broader encoder claim follows.
- **Did the representations complement each other?** Fixed hybrid gains suggest complementarity, but uncertainty and the registered simplicity rule do not justify retaining hybrid complexity.
- **Are changes consistent across folds?** Best regularization point improves 4/5 folds; retained lexical improves 3/5 versus original; retained semantic improves 2/5; retained hybrid improves 2/5. Fold deltas and paired intervals are saved; these are not independent replicates.
- **What is retained?** `lexical-w-original-C0.3-a1` under the predeclared one-SE rule, with no holdout reselection. Its CV mean does not exceed the original baseline, so no additional candidate ZIP is justified by the registered export rule. Preserve the existing Phase 1 submission pending a separately justified future study.
- **Other negative findings:** contraction preservation was not retained; increasing semantic weight to 4 did not establish improvement; no inspected-example rules were introduced. Every completed point, including negative findings, is retained below. No failed model experiment was silently omitted; execution failures, if any, are in `execution_log.json`.

## Complete executed configuration table

| config_id | mean_train_f1 | mean_cv_f1 | std_cv_f1 | pooled_oof_f1 | generalization_gap | total_dimensions_mean | runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid-w-original-C0.01-a0.25 | 0.866494 | 0.632799 | 0.029784 | 0.635745 | 0.233696 | 3043.800000 | 0.241692 |
| hybrid-w-original-C0.03-a0.25 | 0.878878 | 0.644332 | 0.023526 | 0.645114 | 0.234546 | 3043.800000 | 0.258615 |
| hybrid-w-original-C0.1-a0.25 | 0.891555 | 0.646093 | 0.023324 | 0.646401 | 0.245463 | 3043.800000 | 0.276910 |
| hybrid-w-original-C0.3-a0.25 | 0.911735 | 0.649364 | 0.022372 | 0.649739 | 0.262372 | 3043.800000 | 0.278163 |
| hybrid-w-original-C1-a0.25 | 0.951560 | 0.651827 | 0.030256 | 0.652315 | 0.299733 | 3043.800000 | 0.311902 |
| hybrid-w-original-C3-a0.25 | 0.989426 | 0.647034 | 0.033812 | 0.647445 | 0.342391 | 3043.800000 | 0.336476 |
| hybrid-w-original-C10-a0.25 | 1.000000 | 0.638190 | 0.030513 | 0.638798 | 0.361810 | 3043.800000 | 0.400082 |
| hybrid-w-original-C0.01-a1 | 0.770511 | 0.636864 | 0.024873 | 0.637548 | 0.133647 | 3043.800000 | 0.238191 |
| hybrid-w-original-C0.03-a1 | 0.781806 | 0.644984 | 0.024790 | 0.645660 | 0.136822 | 3043.800000 | 0.262169 |
| hybrid-w-original-C0.1-a1 | 0.804863 | 0.651096 | 0.024974 | 0.651657 | 0.153767 | 3043.800000 | 0.263449 |
| hybrid-w-original-C0.3-a1 | 0.850770 | 0.651087 | 0.027355 | 0.651680 | 0.199683 | 3043.800000 | 0.344990 |
| hybrid-w-original-C1-a1 | 0.923331 | 0.656104 | 0.024340 | 0.656609 | 0.267226 | 3043.800000 | 0.338072 |
| hybrid-w-original-C3-a1 | 0.986233 | 0.644402 | 0.026538 | 0.644922 | 0.341831 | 3043.800000 | 0.414685 |
| hybrid-w-original-C10-a1 | 1.000000 | 0.640997 | 0.028848 | 0.641675 | 0.359003 | 3043.800000 | 0.494915 |
| hybrid-w-original-C0.01-a4 | 0.735120 | 0.632015 | 0.019924 | 0.632616 | 0.103105 | 3043.800000 | 0.265988 |
| hybrid-w-original-C0.03-a4 | 0.766646 | 0.638299 | 0.023888 | 0.638795 | 0.128347 | 3043.800000 | 0.302691 |
| hybrid-w-original-C0.1-a4 | 0.812268 | 0.636960 | 0.023086 | 0.637368 | 0.175307 | 3043.800000 | 0.352267 |
| hybrid-w-original-C0.3-a4 | 0.863861 | 0.632081 | 0.021890 | 0.632439 | 0.231780 | 3043.800000 | 0.458055 |
| hybrid-w-original-C1-a4 | 0.933161 | 0.619204 | 0.016571 | 0.619447 | 0.313957 | 3043.800000 | 0.561389 |
| hybrid-w-original-C3-a4 | 0.987233 | 0.615594 | 0.018783 | 0.615927 | 0.371638 | 3043.800000 | 0.808286 |
| hybrid-w-original-C10-a4 | 1.000000 | 0.610354 | 0.018436 | 0.610688 | 0.389646 | 3043.800000 | 1.012251 |
| lexical-c-original-C0.01-a1 | 0.865983 | 0.629615 | 0.019371 | 0.633204 | 0.236368 | 12553.800000 | 0.343518 |
| lexical-c-original-C0.03-a1 | 0.883187 | 0.637575 | 0.026412 | 0.638609 | 0.245612 | 12553.800000 | 0.368558 |
| lexical-c-original-C0.1-a1 | 0.894762 | 0.642831 | 0.026696 | 0.643310 | 0.251930 | 12553.800000 | 0.359401 |
| lexical-c-original-C0.3-a1 | 0.913438 | 0.636669 | 0.025643 | 0.637200 | 0.276770 | 12553.800000 | 0.363047 |
| lexical-c-original-C1-a1 | 0.950002 | 0.632662 | 0.026952 | 0.633257 | 0.317339 | 12553.800000 | 0.381229 |
| lexical-c-original-C3-a1 | 0.985859 | 0.632799 | 0.024039 | 0.633469 | 0.353060 | 12553.800000 | 0.391962 |
| lexical-c-original-C10-a1 | 0.999437 | 0.622421 | 0.024442 | 0.623240 | 0.377015 | 12553.800000 | 0.436047 |
| lexical-w-apostrophe-C0.3-a1 | 0.913560 | 0.639247 | 0.023286 | 0.639568 | 0.274313 | 2665.400000 | 0.188298 |
| lexical-w-original-C0.01-a1 | 0.867181 | 0.618084 | 0.025043 | 0.621461 | 0.249096 | 2659.800000 | 0.148936 |
| lexical-w-original-C0.03-a1 | 0.884733 | 0.632221 | 0.021880 | 0.633357 | 0.252511 | 2659.800000 | 0.179780 |
| lexical-w-original-C0.1-a1 | 0.894751 | 0.637275 | 0.020608 | 0.637714 | 0.257476 | 2659.800000 | 0.151727 |
| lexical-w-original-C0.3-a1 | 0.914374 | 0.641214 | 0.028624 | 0.641597 | 0.273161 | 2659.800000 | 0.152122 |
| lexical-w-original-C1-a1 | 0.950999 | 0.643315 | 0.033554 | 0.643738 | 0.307685 | 2659.800000 | 0.156509 |
| lexical-w-original-C3-a1 | 0.987736 | 0.636687 | 0.034645 | 0.637122 | 0.351049 | 2659.800000 | 0.156803 |
| lexical-w-original-C10-a1 | 0.999875 | 0.632086 | 0.033375 | 0.632642 | 0.367789 | 2659.800000 | 0.162147 |
| lexical-wc-original-C0.01-a1 | 0.887717 | 0.630602 | 0.020926 | 0.631786 | 0.257115 | 15213.600000 | 0.470980 |
| lexical-wc-original-C0.03-a1 | 0.899275 | 0.641553 | 0.022716 | 0.642037 | 0.257722 | 15213.600000 | 0.444768 |
| lexical-wc-original-C0.1-a1 | 0.913363 | 0.646585 | 0.022579 | 0.646957 | 0.266778 | 15213.600000 | 0.450298 |
| lexical-wc-original-C0.3-a1 | 0.941606 | 0.649128 | 0.026469 | 0.649552 | 0.292478 | 15213.600000 | 0.437466 |
| lexical-wc-original-C1-a1 | 0.980603 | 0.647095 | 0.033256 | 0.647615 | 0.333508 | 15213.600000 | 0.484381 |
| lexical-wc-original-C3-a1 | 0.998373 | 0.636749 | 0.034600 | 0.637207 | 0.361625 | 15213.600000 | 0.508875 |
| lexical-wc-original-C10-a1 | 1.000000 | 0.629695 | 0.037769 | 0.630268 | 0.370305 | 15213.600000 | 0.528941 |
| semantic-wc-original-C0.01-a1 | 0.700187 | 0.618583 | 0.015957 | 0.619275 | 0.081604 | 384.000000 | 0.147571 |
| semantic-wc-original-C0.03-a1 | 0.708604 | 0.623262 | 0.014917 | 0.623870 | 0.085341 | 384.000000 | 0.165088 |
| semantic-wc-original-C0.1-a1 | 0.721365 | 0.625923 | 0.018876 | 0.626659 | 0.095442 | 384.000000 | 0.167081 |
| semantic-wc-original-C0.3-a1 | 0.744061 | 0.636448 | 0.021931 | 0.636981 | 0.107613 | 384.000000 | 0.199345 |
| semantic-wc-original-C1-a1 | 0.777986 | 0.637984 | 0.025215 | 0.638477 | 0.140002 | 384.000000 | 0.253236 |
| semantic-wc-original-C3-a1 | 0.813979 | 0.630329 | 0.019994 | 0.630708 | 0.183650 | 384.000000 | 0.296879 |
| semantic-wc-original-C10-a1 | 0.854794 | 0.616342 | 0.019490 | 0.616689 | 0.238452 | 384.000000 | 0.404148 |

## Reproduction and deliverables

From repository root, install `requirements-phase2.lock.txt`, then run:

```bash
.venv/bin/python -m pip install -r requirements-phase2.lock.txt
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m toxicity.phase2 --stage all
PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache .venv/bin/python -m toxicity.phase2_report
.venv/bin/python scripts/build_phase2_notebook.py
.venv/bin/python scripts/execute_notebook.py --notebook assignment3_phase2.ipynb --log artifacts/phase2/notebook_execution.json
```

The default `all` resumes completed stages without repeating final holdout evaluation. For a fresh study use a new `--output` with copied `sources/` permission/metadata records, or run the self-contained Phase 2 notebook, which embeds implementation/tests/evidence and supports explicit official-data paths. A fresh encoder cache requires authorized network access; `PHASE2_CHECKPOINT_CACHE` optionally points to an existing pinned checkpoint cache, and `HF_HUB_OFFLINE=1` then permits offline replay. These are cache locations, not additional data sources. See `verification.json` for actual executed checks and logs; do not infer a successful notebook run until that record confirms it.

Changed files: five `src/toxicity/phase2*.py` modules, `tests/test_phase2.py`, Phase 2 notebook/builder, supplemental dependency lock, `.gitignore`, README Phase 2 instructions and the separate Phase 2 artifacts. All original Phase 1 modules/artifacts/notebook and the dataset README are preserved. Tests cover original equivalence, tokenization, folds/group isolation, one-SE selection, sparse block scaling, bootstrap pairing and embedding contracts, plus existing metric/data/export tests.

Remaining limitations: one encoder, 799 selection rows, rare combinations, lexical-only duplicate groups, unknown pretraining overlap, multiple reused selection comparisons, previously inspected holdout, no independent implicit-toxicity annotations or completed Grok review, and no verified Phase 2 hidden-test result. The official template, authorized direct dataset-download URL, official scoring-code parity, assistance-disclosure policy, course deadline and grading ambiguity remain unresolved. Frozen pretrained-model permission is resolved by the owner's clarification. No external training dataset was used.
