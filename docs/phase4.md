# Phase 4: Kaggle research workflow

This is the current way to run Phase 4. The earlier registration, uv bootstrap and multi-manifest design is superseded; its notes remain in `PHASE4_ENGINEERING_AUDIT.md` and `artifacts/phase4/`. A CUDA smoke of both frozen models, Qwen3-Embedding-0.6B and Qwen3.5-4B, passed on a Tesla T4. Full Phase 4 experiments, corpus JSON rates, new CV scores and a new submission have not run. Phase 1–3 results and `artifacts/submission_best.zip` are unchanged.

The smoke used the notebook kernel, Python 3.13.16, and these builds from `https://download.pytorch.org/whl/cu128`:

```text
torch==2.8.0+cu128
torchvision==0.23.0+cu128
torchaudio==2.8.0+cu128
transformers==5.26.0
```

`torchvision` has to be that cu128 build. A preinstalled Kaggle wheel that does not match `torch` raises `operator torchvision::nms does not exist` before either model can run. The notebook installs the three PyTorch packages from that index, checks the versions, imports `AutoModel` and `Qwen3_5ForCausalLM`, and runs a small CUDA addition before any checkpoint download.

## What is compared

Fifteen configurations, defined only in `src/toxicity/phase4/protocol.py`:

| Configurations | What changes |
| --- | --- |
| R1-A-k3/k5/k10 | Uniform cosine vote, neighbor count |
| R1-B-k3/k5/k10 | Nonnegative cosine-weighted vote |
| R1-C | Generative classification, no demonstrations |
| R1-D | Five random demonstrations from the fitting rows |
| R1-E | Five semantic neighbors as demonstrations |
| R2-A / R3-A | Logistic regression on the norm or pragmatic representation alone |
| R2-B / R3-B | Same, concatenated with the original text embedding |
| R2-C / R3-C | R1-E plus the query's norm or pragmatic representation |

Retrieval uses only the fitting side of a fold. A query row or its near-duplicate group in that index is an error. The 201 rows in `artifacts/phase1/split.json` `validation_indices` are excluded from these folds. Final test inference, after a method's selection is frozen, fits on all 1,000 labeled rows. That 201-row slice is not an independent test.

Classifier heads stay the shared L2 logistic regression: C=1, liblinear, threshold 0.5. Embeddings are the frozen Qwen3-Embedding-0.6B, last non-padding token, L2-normalized, float32. Inputs longer than 128 tokens (1,024 for a generated representation) raise instead of being truncated. The generator is Qwen3.5-4B through the text-only loader, FP16, greedy decoding, thinking disabled, and the union of chat and base end-of-sequence tokens. Invalid JSON is repaired once and then fails. Nothing invents a label.

The recorded comparison point is Phase 3 `qwen-hybrid-C0.3-a1`, mean grouped-CV macro-F1 0.6869. Beating it on this reused split is not a CodaBench result.

Only `configs/phase4.json` is read, and it stores paths and batch sizes. Model revisions, prompts and the fifteen configurations live in code. `configs/models/`, `configs/registered/`, `configs/environments/` and the older `configs/phase4_*.json` files are historical snapshots.

## Run on Kaggle

1. Enable Internet and one Tesla T4. Upload `notebooks/phase4_research_kaggle.ipynb`.
2. Put the repository at `CODE_DIR`, or set `GIT_REVISION` to the commit that should be cloned. The notebook does not install a second Python and does not hash the source tree.
3. Mount the official CSVs. The notebook's default paths are the existing Kaggle dataset. There is still no verified public download URL; the CodaBench starting kit is the authorized source.
4. Leave `MODE = "smoke"` and run all cells. The install cell records `environment.json` and refuses to continue when the cu128 versions or the CUDA addition do not match. Read `preflight.json`, then `smoke.json`. A failure stops there and keeps the logs already written under the output directory.
5. Set `MODE = "full"` and the methods to run. Start with `retrieval`. The same `OUTPUT_DIR` reuses completed folds and successful generations. Download the bundle at the end of the session.
6. To continue later, keep that output directory (or restore the bundle into it) and use the same code, models and batch sizes. A change of prompt, checkpoint or token limit needs a new directory.

Local CPU check, without model weights:

```bash
PYTHONPATH=src python -m toxicity.phase4 check
PYTHONPATH=src python -m pytest -q
```

`PYTHONPATH=src python -m toxicity.phase4 smoke` on this Mac is expected to stop, because generation requires CUDA. `PYTHONPATH=src python -m toxicity.phase4 smoke --mock --output /tmp/phase4-mock` exercises the pipeline with a fake generator and must not be treated as a result.

## What is still unverified

A clean Kaggle session has not been re-run from this notebook revision in the current workspace. The T4 smoke above is the evidence for the package set. Still unmeasured: peak memory during a full method, corpus-wide JSON failures, throughput, the fifteen CV scores, and a new competition submission.
