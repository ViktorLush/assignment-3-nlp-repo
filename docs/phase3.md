# Phase 3 status and tooling

Local research was stopped by the owner. EXP08/09 and DeBERTa EXP10A/B/C completed; EXP11 stopped after one outer fold. EXP12 and extra seeds did not run. `artifacts/phase3/interruption_status.json` records that historical stop. A later owner-requested best-model submission is a separate export, not completion of the study.

Use `python scripts/make_submission.py` for the best completed model. It runs only the necessary frozen inference and linear refit. It never calls the research stage runner. Raw historical logs are retained as evidence; current commands print only major steps by default. Detailed epoch curves/configurations remain in JSON, and `--verbose` enables console detail.

Notebook utilities:

```bash
python scripts/notebooks/build_phase1.py
python scripts/notebooks/build_phase2.py
python scripts/notebooks/execute.py --notebook path/to/notebook.ipynb --timeout 300
```

Builders generate drafts under `artifacts/notebooks/`; original executed notebooks stay unchanged. Building performs no model training. The Phase 3 builder remains an unfinished full-study draft: its cached mode explicitly refuses to train an incomplete stage. A complete Phase 3 notebook run has not been verified. Rebuilding Phase 1/2 after refactoring has a separate execution status from the historical executed notebooks. The official course template is still unavailable behind sign-in.

Research entry points remain `python -m toxicity.phase1`, `python -m toxicity.phase2`, and `python -m toxicity.phase3` with `PYTHONPATH=src`. These can train models and should only be called intentionally. No such study is launched by setup, submission generation or documentation tools. Source registration/review and integrity verification live in `scripts/research/`.

Public model IDs/revisions, licenses, preprocessing, split indices and original configurations remain in each phase's manifest and sources. Qwen uses pinned frozen weights, last-nonpadding-token pooling and L2 normalization, original text, no instruction, max_length 128 and float32. Hybrid features normalize the complete word/character block to unit norm and concatenate a unit semantic block with alpha 1. Five independent L2 logistic heads use C = 0.3 and threshold 0.5.

Set `PHASE3_CHECKPOINT_CACHE` to reuse another pinned weight-cache location. With weights available, `HF_HUB_OFFLINE=1` supports offline inference. Cache fingerprints include checkpoint, input sequence/row IDs, settings and device. No external downstream dataset or model API is used. MPS training has documented nondeterministic scatter/embedding backward operations; seeds cannot promise bitwise neural replay. CUDA dispatch has not been tested here. A fresh CPU environment reproduced all 20 linear configurations exactly using saved frozen embeddings.

The original pre-cleanup source is archived, and integrity checks distinguish unchanged evidence from authorized source refactoring. No primary manifest, measured prediction artifact, original archive, input CSV, supplied README or PDF was rewritten during cleanup.
