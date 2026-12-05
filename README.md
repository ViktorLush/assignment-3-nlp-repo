NLP Assignment 3: Phases 1 and 2
==============================

This project predicts five binary majority-vote annotation targets per English text. The target order and official class-macro F1 metric live in `src/toxicity/data.py` and `src/toxicity/metrics.py`. The original dataset description in `data/public_data/README.md` is preserved.

Tested environment: CPython 3.14.6 on macOS arm64, CPU with one numerical-library thread. Other Python versions and platforms have not been verified. `requirements.txt` pins direct dependencies; `requirements.lock.txt` captures the clean verification environment's full dependency set. `artifacts/environment.lock.txt` additionally includes PDF inspection tools used during development.

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pytest -q
PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache .venv/bin/python -m toxicity.phase1
.venv/bin/python scripts/build_notebook.py
.venv/bin/python scripts/execute_notebook.py
```

`requirements.txt` is also an installation entry point. The runner accepts `--train`, `--test`, `--sample-ones`, `--sample-zeros`, `--output`, and `--submission`; see `--help`. Missing files fail explicitly. Defaults follow the supplied tree:

```text
data/public_data/train.csv
data/public_data/README.md
data/test.csv
data/submission.csv
data/submission-2.csv
info/assignment-3-toxicity-across-cultures.pdf
info/assignment-evaluation-criterion-2.pdf
```

Acquire these datasets manually through the authorized [competition Files / Starting Kit](https://www.codabench.org/competitions/18753/). No working authorized direct file URL has been verified; the notebook documents this unresolved course download requirement rather than inventing a URL. Never supply hidden labels or organizer-only resources. No data are uploaded by these commands.

The pipeline reproduces the initial integrity audit, computes train-only length/label/near-duplicate analysis, saves a grouped iterative multilabel holdout, evaluates two constants and one fixed word+character TF-IDF Logistic Regression model, selects by holdout F1, refits on all labeled training rows, and exports `artifacts/submission.zip`. The three high lexical-overlap pairs are grouped at cosine >= 0.80 before splitting; 20% of groups yields 799 fitting and 201 validation rows. Grouping and normalization are for split integrity only. The model's own vectorizers are fitted inside its training pipeline. The selected method and unchanged 0.5 thresholds are recorded before test inference. Neither test contents nor leaderboard feedback guide model selection.

`artifacts/phase1/` contains the data audit, train-only EDA and plot, split indices and diagnostics, run configuration/history, per-culture metrics, validation predictions/errors, model selection, and ZIP verification. Each invocation appends an actual run record; fixed reports reflect its latest run. A saved split mismatch or changed input fingerprint fails instead of silently switching protocols. An interrupted or failed run must not be interpreted as a completed result; check `run.json`.

`assignment3_phase1.ipynb` is a provisional report, with embedded readable copies of source code and tests generated from this repository. It installs dependencies, supports explicit local data paths, and executes the complete experiment without requiring local helper modules. To use different notebook input paths, set `TOXICITY_TRAIN_PATH`, `TOXICITY_TEST_PATH`, `TOXICITY_SAMPLE_ONES_PATH`, and `TOXICITY_SAMPLE_ZEROS_PATH`; `TOXICITY_OUTPUT_DIR` chooses the artifact directory. `scripts/execute_notebook.py` starts a fresh kernel using its own Python interpreter, clears old outputs, and records successful execution or failure in `artifacts/notebook_execution.json`. Rebuild and re-execute the notebook after changing source files. This is not the unavailable official template or a completed final course submission.

Measured results and interpretation are in the executed notebook. All local scores use `group_iterative_holdout_seed42`; they are method-selection scores from one holdout. Supplied leaderboard references use a different, hidden test evaluation. No hidden-test score has been obtained, and the archive has not been submitted to CodaBench or Canvas.

Phase 1 constraints and source evidence are in `artifacts/sources/source_review.json`. The official template, authorized download links, scoring-code parity, AI-assistance rules, course deadline, and the rubric's results-points ambiguity still need resolution. The owner subsequently confirmed that pretrained/frozen encoders are allowed, with only official data used for downstream training; that permission is recorded in the separate Phase 2 sources. No Transformer fine-tuning has run.

Phase 2 performs a pre-registered sequential ablation study inside the original 799 fitting rows, using five fixed grouped multilabel folds and the official metric. It evaluates regularization, word/character branches, contraction-preserving tokenization, one frozen MiniLM encoder, and sparse lexical/semantic concatenation. All 50 unique configurations and negative findings are retained. The final choice uses the predeclared one-standard-error simplicity rule, and is frozen before a final batch on the previously inspected 201-row holdout.

Phase 2 setup and resumable execution:

```bash
.venv/bin/python -m pip install -r requirements-phase2.lock.txt
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m toxicity.phase2 --stage all
PYTHONPATH=src MPLCONFIGDIR=.cache/matplotlib XDG_CACHE_HOME=.cache .venv/bin/python -m toxicity.phase2_report
.venv/bin/python scripts/build_phase2_notebook.py
.venv/bin/python scripts/execute_notebook.py --notebook assignment3_phase2.ipynb --log artifacts/phase2/notebook_execution.json
```

`--stage` also accepts `init`, `00` through `07`, and `final`. Default output is `artifacts/phase2/`; original Phase 1 files are checked against saved hashes. Completed configurations resume from verified OOF artifacts; the final holdout batch is preserved instead of repeated. For a fresh CLI reproduction, create a new output directory, copy `artifacts/phase2/sources/` into its `sources/`, and use `--output <new-directory>`. The public model download is pinned to a revision and contains only weights/tokenizer/configuration. It uses no external model API or training corpus. `PHASE2_CHECKPOINT_CACHE` optionally selects an existing pinned model-weight cache; with that cache populated, `HF_HUB_OFFLINE=1` permits offline replay.

`assignment3_phase2.ipynb` embeds all implementation, tests, permission/source metadata, and the frozen Phase 1 evidence required for exact reproduction. Set `TOXICITY_TRAIN_PATH`, `TOXICITY_TEST_PATH`, and optionally `TOXICITY_PHASE2_OUTPUT`. Its default output is `artifacts/phase2_notebook_reproduction/` relative to the notebook working directory, preserving the original study. A fresh-kernel run outside the repository is recorded in `artifacts/phase2/notebook_execution.json`; comparative verification is in `artifacts/phase2/verification.json`.

Read `artifacts/phase2/PHASE2_REPORT.md` for the complete ablation tables, fixed-C versus independently optimized comparisons, fold variability, generalization gaps, per-culture results, costs and limitations. `GROK_HANDOFF.md` indexes aligned OOF predictions, diagnostics, group bootstrap intervals and local representative examples. No data or message were sent to Grok. The owner reports a Phase 1 CodaBench score of 0.658505219039076; submission evidence remains unverified, and that score was excluded from selection.

The Phase 2 rule retains word-only TF-IDF at C=0.3. Stronger regularization reduces the training gap without a clear validation gain; the tested frozen encoder does not outperform independently regularized lexical features; the hybrid shows possible complementarity but is not retained under the simplicity rule. Its higher final holdout score does not change the frozen choice. The retained configuration's inner-CV mean does not exceed the original baseline, so the registered export condition is not met and no new candidate ZIP is generated. The existing Phase 1 submission remains unchanged. No CodaBench/Canvas upload was performed.

After the study, the owner explicitly requested a final submission ZIP. `artifacts/submission_final.zip` now contains predictions from the unchanged frozen Phase 2 selection (word-only TF-IDF, five Logistic Regression heads, C=0.3, threshold=0.5), refitted on all 1,000 labeled training rows. This separate export preserves the Phase 1 archive and the historical Phase 2 results. It was reopened and verified against every raw test text and row position; no upload or hidden-test score is claimed. Reproduce with `.venv/bin/python scripts/make_final_submission.py`; actual configuration, input fingerprints, execution history, and export checks are in `artifacts/final_submission/`.
