# Independent research handoff — Phase 3

No message or data were sent to another research agent. Read PHASE3_REPORT.md and source limitations first. Do not select configurations from qualitative examples or infer national stereotypes.

- Manifest and checkpoint revisions: experiment_manifest.json; sources/*_metadata.json and *_README.md.
- Full measured comparison: experiment_results.csv; folds: fold_metrics.csv; cultures: culture_metrics.csv.
- Controlled adaptation: adaptation_ablation.csv; all epoch curves: training_curves/; internal stopping splits: splits/.
- Aligned799-row OOF: predictions/<config_id>.npz (row_ids,group_ids,fold_ids,y_true,probabilities,predictions,config_id). References are in ../phase2/predictions/ with identical keys/alignment.
- Official metric and full diagnostics: configurations/<config_id>.json; reference records: references/.
- Paired transitions, descriptive group intervals and local examples: paired_diagnostics/*.json and *.examples.csv.
- All slices: slice_metrics.csv. Exact match/Hamming and prediction diversity: configuration diagnostics.
- Frozen final choice: model_selection.json. Historical comparison: historical_batch.json and holdout/*.json; these201rows are already inspected.
- Candidate ZIP checks: submission_verification.json if criterion met; test_predictions.npz contains inference only, never selection evidence.
- Actual environment/checks: environment.json, smoke_neural.json, tests_final.log, pip_check.log, execution_log.json, preservation verification.

Questions: does adaptation correct frozen errors; does conditioning preserve explicit hostility and improve disputed annotations; are lexical/semantic errors complementary? Implicit/nonliteral/shortcut categories have not been independently annotated. Use paired corrections and introduced errors, not selected success anecdotes. Distinguish all selection diagnostics from independent evidence. Seed repeats cover only the selected neural architecture. Full nested CV was not run. Do not use competition feedback for tuning.
