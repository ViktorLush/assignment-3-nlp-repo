# Refactoring notes, Phase 4

The repository had become a launcher for a launcher. Phase 4 could not be run without a second Python, a hashed lock, a registered manifest and a notebook that embedded another copy of the runner. Those layers were added to stop environment drift. They became the thing that failed.

## What stayed

- Label order, the official macro-F1, CSV contracts and the submission ZIP.
- The frozen 799/201 split and the rule that retrieval may see only the fitting side of a fold.
- The fifteen comparisons: neighbor votes, random versus retrieved demonstrations, and norm or pragmatic representations used alone, concatenated, or added to the retrieved prompt.
- Qwen3-Embedding-0.6B at `97b0c614be4d` and Qwen3.5-4B at `851bf6e806ef`, text-only FP16, greedy decoding, thinking off, and the union of chat and base stop tokens.
- Phase 1–3 modules and `artifacts/phase1`, `artifacts/phase2`, `artifacts/phase3`, `artifacts/submissions`. They are the record of completed measurements. Rewriting them would not make the next experiment easier and could change a result that is already cited.
- `artifacts/submission_best.zip`. Phase 4 exports are candidates beside it, not replacements.

## What was removed from the active path

- A managed CPython installed inside the notebook with uv.
- Source-tree hashes, atomic study publication, quarantine directories and separate scientific/execution/operational identities.
- `register_phase4.py`, `verify_phase4.py`, `package_phase4.py` and `build_phase4.py`.
- The modules `configuration`, `dependencies`, `kaggle`, `lifecycle`, `study`, `runner` and `analysis`.
- The notebook's hidden bootstrap cell. The notebook now installs `requirements-phase4.txt` and calls `python -m toxicity.phase4`.

Historical JSON under `configs/registered/`, `configs/models/` and `configs/phase4_*.json` is not read. The live path file is `configs/phase4.json`. Model and prompt choices are in `src/toxicity/phase4/protocol.py` and `prompts.py`.

## What replaced it

`src/toxicity/phase4/experiment.py` loads the frozen split, runs one configuration at a time, resumes a completed fold, and refuses a corpus run until `smoke.json` records a real CUDA smoke for the same study. A change of prompt, checkpoint or token limit changes that identity, so old predictions are not reused under a new method. Failed generations stay failed and can be retried; they are never filled with a label.

The generator is closed before the encoder is loaded. Cache keys include the request, the fitting labels and the decoding settings. They do not include a hash of the whole repository.

## What is not claimed

No Phase 4 score exists. The Kaggle image has not installed these requirements, and the 4B model has not been run on a T4 since this simplification. Local checks were `PYTHONPATH=src python -m toxicity.phase4 check`, a mock smoke, and the unit tests: 93 passed on Python 3.14.6 / PyTorch 2.15.0, and the Phase 4 tests also passed on Python 3.12.13 / PyTorch 2.8.0. The project `.venv` has no PyTorch, so the same suite skips the twelve Torch tests there.
