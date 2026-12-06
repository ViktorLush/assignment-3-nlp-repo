# Phase4 implementation handoff

No new Phase4 experiment has executed. Blank scores mean unavailable, not zero. Historical references below were verified against saved aligned OOF; no model was rerun.

| method | config_id | mean_cv_f1 | std_cv_f1 | Ethiopia | India | Italy | Nigeria | Russia | runtime_seconds | status |
|---|---|---|---|---|---|---|---|---|---|---|
| prior:tfidf | lexical-wc-original-C1-a1 | 0.6471 | 0.0333 | 0.6531 | 0.6568 | 0.6516 | 0.6388 | 0.6352 | 0.4844 | historical completed reference |
| prior:tfidf_regularized | lexical-wc-original-C0.3-a1 | 0.6491 | 0.0265 | 0.6519 | 0.6555 | 0.6640 | 0.6263 | 0.6479 | 0.4375 | historical completed reference |
| prior:minilm | semantic-wc-original-C1-a1 | 0.6380 | 0.0252 | 0.6266 | 0.6644 | 0.6453 | 0.6003 | 0.6533 | 0.2532 | historical completed reference |
| prior:minilm_hybrid | hybrid-w-original-C1-a1 | 0.6561 | 0.0243 | 0.6441 | 0.6652 | 0.6777 | 0.6391 | 0.6544 | 0.3381 | historical completed reference |
| prior:qwen | qwen-semantic-C1-a1 | 0.6822 | 0.0194 | 0.6441 | 0.7102 | 0.6990 | 0.6753 | 0.6824 | 0.4143 | historical completed reference |
| prior:qwen_hybrid | qwen-hybrid-C0.3-a1 | 0.6869 | 0.0241 | 0.6831 | 0.7060 | 0.6998 | 0.6587 | 0.6868 | 0.8419 | historical completed reference |
| prior:deberta_frozen | deberta-frozen-five-seed42 | 0.3684 | 0.0062 | 0.3364 | 0.3769 | 0.4115 | 0.3557 | 0.3615 | 188.9366 | historical completed reference |
| prior:deberta_last2 | deberta-last2-five-seed42 | 0.5676 | 0.0228 | 0.5872 | 0.5573 | 0.5926 | 0.4725 | 0.6285 | 304.2343 | historical completed reference |
| prior:deberta_full | deberta-full-five-seed42 | 0.6327 | 0.0337 | 0.6479 | 0.6173 | 0.6574 | 0.5815 | 0.6595 | 774.5307 | historical completed reference |
| retrieval | R1-A-k3 | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-A-k5 | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-A-k10 | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-B-k3 | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-B-k5 | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-B-k10 | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-C | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-D | — | — | — | — | — | — | — | — | not_executed |
| retrieval | R1-E | — | — | — | — | — | — | — | — | not_executed |
| cultural_norms | R2-A | — | — | — | — | — | — | — | — | not_executed |
| cultural_norms | R2-B | — | — | — | — | — | — | — | — | not_executed |
| cultural_norms | R2-C | — | — | — | — | — | — | — | — | not_executed |
| pragmatics | R3-A | — | — | — | — | — | — | — | — | not_executed |
| pragmatics | R3-B | — | — | — | — | — | — | — | — | not_executed |
| pragmatics | R3-C | — | — | — | — | — | — | — | — | not_executed |

See docs/phase4.md and local_verification.json. A real Kaggle run will generate detailed diagnostics and replace this pending overview in its own output directory.
