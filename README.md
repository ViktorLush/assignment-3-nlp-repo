# Toxicity Classification Across Cultures

Predict five binary majority-vote annotation targets per English text: Ethiopia, India, Italy, Nigeria, Russia. The official metric averages binary class-macro F1 equally across the five targets. Dataset labels describe the supplied annotations, not universal national opinions.

## Phase 4 on Kaggle

Use [the Kaggle notebook](notebooks/phase4_research_kaggle.ipynb) and [execution instructions](docs/phase4.md) for retrieval, norm and pragmatic research. Fifteen configurations are preregistered. Full Phase 4 experiments have **not** run; local verification uses synthetic data and mocks. Push the reviewed changes yourself before cloning them on Kaggle. Default notebook mode is `smoke`; expensive work requires explicit full mode on Kaggle CUDA. Previous results and the best completed-model ZIP below are preserved.

## Submission

The best **completed** configuration is frozen Qwen3-Embedding-0.6B + word/character TF-IDF + five Logistic Regression heads, C=0.3, equal feature-block weights, threshold=0.5. Mean grouped-CV Macro F1: **0.6869**. This is a reused validation selection score, not a CodaBench test score.

```bash
python -m pip install -r requirements-phase3.lock.txt
python scripts/make_submission.py
```

Output: **`artifacts/submission_best.zip`**. The script refits only the selected linear heads on all 1,000 official labeled rows and applies the frozen encoder. It does not run CV or resume neural training. A completed archive is verified and reused on repeat calls. No upload is performed.

`artifacts/submissions/best/` contains the decision frozen before inference, compact run/verification record, and predictions. Existing `submission.zip` (Phase 1) and `submission_final.zip` (Phase 2) remain historical archives. To reproduce the earlier Phase 2 method separately, use `--model phase2`. Use `--verbose` only when detailed model progress is needed.

## Structure

```text
src/toxicity/
  data.py, metrics.py, export.py    # shared contracts, metric and ZIP format
  models.py, linear.py             # classifiers and fold-local feature construction
  embeddings.py, runtime.py        # frozen inference, caches and quiet device setup
  submission.py                   # selected-model refit and export
  utils.py, preservation.py        # records and historical integrity checks
  phase1.py, phase2*.py, phase3*.py # research protocols and diagnostics
scripts/
  make_submission.py              # one submission entry point
  notebooks/                      # three report builders and one executor
  research/                       # source review, registration and verification
artifacts/
  submissions/                    # current export decisions and predictions
  phase1/, phase2/, phase3/        # measured research evidence; original files retained
  cleanup/, archive/              # refactor checks and original source snapshot
  notebooks/                      # newly generated drafts; historical notebooks unchanged
```

Data: `data/public_data/train.csv`, `data/test.csv`. The supplied dataset README, examples and PDFs remain unchanged. Acquire data through authorized [CodaBench Files / Starting Kit](https://www.codabench.org/competitions/18753/); no working direct download URL is verified. Missing or changed inputs fail explicitly. No input text is sent to external APIs.

## Results and checks

[Experiment overview](docs/experiments.md) summarizes completed and interrupted work. The complete measured configuration/holdout inventory is `artifacts/phase3/all_runs_summary.csv`. Detailed original reports remain under each phase; the Phase 3 report is an interim snapshot, not a completed study.

```bash
python -m pytest -q
```

Tested: CPython 3.14.6 on macOS, PyTorch 2.15.0 / Transformers 5.26.0, Apple M5 Pro MPS. CUDA is implemented but untested here. Use `requirements.lock.txt` for CPU baselines, `requirements-phase3.lock.txt` for the tested full environment; the phase-specific lock files preserve historical dependencies. Frozen weights/cache files stay outside version control.

Research runners are separate from submission generation. Do not start local research runs implicitly. For notebook tooling and research status, read [Phase 3 notes](docs/phase3.md). Existing executed Phase 1/2 notebooks retain embedded original source; regenerated drafts use current helpers. The authorized cleanup preserves original source bytes in `artifacts/archive/source_before_cleanup.zip`, with hash-checked migration metadata in `artifacts/cleanup/manifest.json`.

The official course notebook template still requires sign-in. Direct data downloads, official scoring-code parity and competition-specific assistance/external-model policies are not independently verified. The owner permits pretrained weights and only official data for downstream fitting. Student review and required disclosure remain necessary. No new evaluated CodaBench submission evidence has been obtained.
