# Measured experiments

All Phase 2/3 ordinary CV values use the same five grouped multilabel folds over 799 fitting texts, seed 42, official class-macro F1 and threshold 0.5. The 201-row holdout was inspected previously and is historical only. CV means are selection diagnostics; fold SD and descriptive group bootstrap intervals do not establish independent significance. Test inputs never guide model selection.

| Method | Mean CV F1 | Status |
|---|---:|---|
| Original word+char TF-IDF, C=1 | 0.6471| Complete |
| Best original-feature regularization, C=0.3 | 0.6491| Complete |
| Phase 2 retained word-only model | 0.6412| Complete |
| Best MiniLM semantic model | 0.6380| Complete |
| Best MiniLM hybrid | 0.6561| Complete |
| Frozen Qwen, C=1 | 0.6822| Complete |
| Qwen + word/char TF-IDF, C=0.3, alpha=1 | **0.6869**| Best completed configuration|
| Frozen DeBERTa, trainable pooler/head | 0.3684| Complete |
| DeBERTa last two layers | 0.5676| Complete |
| Full DeBERTa fine-tuning | 0.6327| Complete |
| Culture-conditioned DeBERTa |—| Stopped by owner: 1/5 folds complete; fold 0=0.6294|
| Lexical/neural probability ensemble |—| Not executed |
| Additional neural seeds |—| Not executed |

Phase 1 historical holdout: constant 0 = 0.3327, constant 1 = 0.3340, TF-IDF = 0.6522. Phase 2 contains 50 unique completed configurations. Phase 3 contains 23 completed configurations:5 Qwen semantic,15 hybrid,3 DeBERTa adaptations. Full configurations, holdout values, SD and artifact paths are in `../artifacts/phase3/all_runs_summary.csv`.

A restricted nested diagnostic selecting only among the 20 registered frozen/hybrid choices yielded outer-fold F1 **0.6776 ± 0.0231**. It does not evaluate complete neural/architecture selection. Its supplementary protocol was recorded after ordinary frozen CV was seen but before nested fits. One CPU diagnostic was interrupted and repeated using the original MPS embeddings; partial CPU evidence remains separate and excluded.

Qwen and its hybrid improve over original TF-IDF in all five ordinary folds. The hybrid's smaller advantage over pure Qwen remains inconclusive: paired pooled-F1 delta 0.0047, descriptive 95% interval [-0.0047, 0.0156]. Adaptation improves over the short-budget frozen DeBERTa control, but that control is not an optimized frozen-representation ceiling. None of the completed DeBERTa variants beats the original lexical baseline. Culture-conditioning effectiveness remains unknown.

Before export, the owner requested the best completed model and ended further local research. The frozen production decision is recorded separately under `artifacts/submissions/best/`; this does not mark the interrupted Phase 3 study complete. No new historical-holdout or CV search is needed for export. Supplied leaderboard references and the owner-reported Phase 1 score 0.658505219039076 concern different hidden-test evaluations; no verified ID/link for that owner report is available.
