Phase 3: semantic representations and task adaptation
===================================================

Read `artifacts/phase3/PHASE3_REPORT.md` for measured results and limitations, `GROK_HANDOFF.md` for aligned predictions, and `experiment_manifest.json` for the immutable primary protocol. The new implementation is separate from Phases1/2; previous code, data, notebooks and submission archives are protected by hashes.

Tested locally: Python3.14.6, PyTorch2.15.0, Transformers5.26.0, Apple M5 Pro MPS,24GiB shared memory. CUDA execution is implemented but untested here. Model weights need roughly2GB disk storage plus active optimizer/checkpoint/cache space. MPS backward operations report nondeterministic scatter/embedding reductions, so fixed seeds do not promise bitwise replay across runs or hardware. Use the actual environment lock for local reproduction:

```bash
python -m pip install -r requirements-phase3.lock.txt
python -m pytest -q
PYTHONPATH=src python -m toxicity.phase3 --stage all
```

`requirements-phase3.txt` is a smaller direct-dependency entry point; the lock records all installed dependencies. The CLI accepts `--root`, `--output`, and individual stages08,09,smoke,10A,10B,10C,11,12,nested,final,report. Source metadata and the manifest must exist before running. `scripts/init_phase3.py` creates the initial registration only if absent; source cards/metadata must be retrieved from the public IDs recorded in that script. Do not silently overwrite an existing protocol or use a mismatched training CSV. A new reproduction directory should use the embedded standalone notebook, which includes protocol, evidence, code and tests.

`assignment3_phase3.ipynb` supports two explicitly labeled modes. Default: verify and resume embedded completed records, recompute comparisons, test code and revalidate the candidate ZIP. Set `PHASE3_RETRAIN=1` before the kernel starts to retrain every registered model from pinned public checkpoints using the same splits. The latter requires more compute; a successful cached replay is not evidence that notebook retraining was executed. `scripts/build_phase3_notebook.py` regenerates the embedded notebook from the current executed study; `scripts/execute_phase3_notebook.py` verifies all cells in a fresh kernel and records the actual mode/status.

Supply the official CSVs using `TOXICITY_TRAIN_PATH` and `TOXICITY_TEST_PATH`. Acquire them manually through authorized CodaBench Files/Starting Kit access: no working direct URL is verified and no URL is invented. Set `PHASE3_CHECKPOINT_CACHE` to reuse a downloaded public checkpoint cache. With weights present, `HF_HUB_OFFLINE=1` disables further Hub retrieval. No training/test text is sent to external APIs.

For CUDA/Colab: use the same notebook with a GPU runtime, set `PHASE3_RETRAIN=1`, point to the official CSVs, and run all cells. Model/device dispatch selects CUDA automatically. This is an executable workflow, not a claim of successful CUDA execution. Reusing an active MPS optimizer/RNG checkpoint on CUDA has not been validated; start in a new reproduction directory. Do not reduce folds, change checkpoints, use evaluation labels for early stopping, or select a favorable seed. The local runtime gates do not prohibit CUDA execution of the unchanged protocol.

All ordinary CV means are reused selection diagnostics. The201-row holdout is already inspected and cannot reopen selection. Restricted nested CV assesses only the original20frozen/hybrid candidates; its supplemental protocol was saved after their ordinary CV results were seen and before nested evaluation. It does not evaluate the complete Phase3 neural-selection procedure. Fixed equal-weight ensemble selection is also diagnostic. Global selection and export criteria remain unchanged.

Only an eligible frozen final choice may produce `artifacts/submission_phase3.zip`; no automatic upload occurs. Existing `artifacts/submission.zip` and `artifacts/submission_final.zip` remain unchanged. Current source-policy/template/download/scoring-parity limitations and missing evaluated submission evidence are documented in the report. Student review and required assistance disclosure remain necessary.
