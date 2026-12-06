# Toxicity Classification Across Cultures

Predict five binary majority-vote annotation targets per English text: Ethiopia, India, Italy, Nigeria, Russia. The official metric averages binary class-macro F1 equally across the five targets. Dataset labels describe the supplied annotations, not universal national opinions.

## Phase 4 on Kaggle

Use [the Kaggle notebook](notebooks/phase4_research_kaggle.ipynb) and [execution instructions](docs/phase4.md). The notebook installs the cu128 PyTorch build that passed a Tesla T4 smoke test of both frozen models, then calls `python -m toxicity.phase4`. Fifteen configurations are fixed in `src/toxicity/phase4/protocol.py`. Full Phase 4 experiments have **not** run. Default notebook mode is `smoke`; corpus work requires `full` on a CUDA GPU. Previous results and the best completed-model ZIP below are preserved.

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
  data.py, metrics.py, export.py     # shared contracts, metric and ZIP format
  models.py, linear.py               # classifiers and fold-local feature construction
  embeddings.py, runtime.py          # frozen encoder, caches and device setup
  submission.py                      # selected-model refit and export
  phase1.py, phase2*.py, phase3*.py  # completed earlier studies
  phase4/                            # retrieval, norms and pragmatics
scripts/make_submission.py           # current best ZIP only
notebooks/phase4_research_kaggle.ipynb
artifacts/phase1/, phase2/, phase3/  # measured evidence; left in place
artifacts/submissions/               # frozen submission decision
```

Data: `data/public_data/train.csv`, `data/test.csv`. The supplied dataset README, examples and PDFs remain unchanged. Acquire data through authorized [CodaBench Files / Starting Kit](https://www.codabench.org/competitions/18753/); no working direct download URL is verified. Missing or changed inputs fail explicitly. No input text is sent to external APIs.

## Results and checks

[Experiment overview](docs/experiments.md) summarizes completed and interrupted work. The complete measured configuration/holdout inventory is `artifacts/phase3/all_runs_summary.csv`. Detailed original reports remain under each phase; the Phase 3 report is an interim snapshot, not a completed study.

```bash
python -m pytest -q
```

Tested locally after the Kaggle dependency fix on CPython 3.14.6 with PyTorch 2.15.0, and the Phase 4 tests on CPython 3.12.13 with PyTorch 2.8.0. Those interpreters are not the Kaggle image. The verified Kaggle smoke used Python 3.13.16, `torch==2.8.0+cu128`, `torchvision==0.23.0+cu128`, `torchaudio==2.8.0+cu128` and `transformers==5.26.0` on a Tesla T4. Full Phase 4 runs have not been executed. Use `requirements.lock.txt` for CPU baselines and `requirements-phase3.lock.txt` for the earlier full environment. Frozen weights stay outside version control.

Research runners are separate from submission generation. Do not start local research runs implicitly. For notebook tooling and research status, read [Phase 3 notes](docs/phase3.md). Existing executed Phase 1/2 notebooks retain embedded original source; regenerated drafts use current helpers. The authorized cleanup preserves original source bytes in `artifacts/archive/source_before_cleanup.zip`, with hash-checked migration metadata in `artifacts/cleanup/manifest.json`.

The official course notebook template still requires sign-in. Direct data downloads, official scoring-code parity and competition-specific assistance/external-model policies are not independently verified. The owner permits pretrained weights and only official data for downstream fitting. Student review and required disclosure remain necessary. No new evaluated CodaBench submission evidence has been obtained.
