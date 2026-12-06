# Qwen3.5 Phase 4 update

Primary model: [Qwen/Qwen3.5-4B at 851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a), Apache 2.0. The official [text-only API](https://huggingface.co/docs/transformers/model_doc/qwen3_5) uses `Qwen3_5ForCausalLM`; the published repository contains a multimodal configuration, so the text loader extracts `text_config` and maps language weights. A synthetic full-checkpoint-to-text regression confirms that no language weights are reinitialized and no vision module is instantiated.

The main deliverable remains `notebooks/phase4_research_kaggle.ipynb`. It defaults to batch size 1, FP16, left padding, `enable_thinking=False`, deterministic greedy decoding and SDPA math. The checkpoint's BF16 default is overridden. `CUBLAS_WORKSPACE_CONFIG=:4096:8` is set before launching GPU subprocesses; the command-line runner also sets it before Torch initialization. No optional FlashAttention/FLA/causal-conv kernels are installed or fetched. The slower DeltaNet reference implementation is used. A finite-logits processor fails on NaNs/+Inf or fully masked logits before argmax.

## Verified and pending

- Complete hash-locked Linux dependency resolution: Python 3.11 and constrained 3.12. Direct pins include Torch 2.8.0, Transformers 5.26.0, Hugging Face Hub 2.6.0, safetensors 0.8.0 and tokenizers 0.23.3.
- An isolated macOS Python 3.11.15 CPU environment passed 108 tests in 70.61s, including the formerly failing Phase 2 L2 compatibility test. This test remains enabled: older sklearn exposes `penalty='l2', l1_ratio=None`, while newer APIs expose `l1_ratio=0`. Feature/head probability equivalence is still asserted.
- Real tiny random-weight tests cover FP16 Qwen3.5 forward/generation, text-only loading from a full tiny multimodal checkpoint, and the unchanged 1024-dimensional Qwen embedding helper with float32 pooling/normalization and cache reuse. Only fabricated test sentences were used.
- Full checkpoint FP16 inference, complete memory fit and Kaggle Run all on a physical T4 remain **unverified**. This machine is macOS without CUDA. Neither full model weights nor official-corpus embeddings/generations/CV were run locally.

The T4 path explicitly avoids BF16 and checks CUDA capability/wheel support for `sm_75`. The mandatory two-example Kaggle smoke saves `gpu_smoke.json` with actual GPU/capability, model class, parameter dtype, loading diagnostics, finite-logits checks, schema-valid outputs and CUDA peak allocated/reserved memory. A failure saves `gpu_smoke_failure.json`, per-attempt caches and a bundle; full evaluation requires a completed smoke matching the registered runtime. Inspect this evidence before claiming T4 compatibility. Estimated weight storage is about 8 GB for the 4B model, with additional activation/KV/recurrent-state/workspace overhead; batch size 1 and the math backend do not guarantee fit in 16 GB. Allow 20–30 GB disk. Throughput is unmeasured.

## Structured JSON failures

No real Kaggle failure outputs were supplied in the repository. We therefore cannot diagnose the previous failures conclusively. Verified limitations of the old adapter were missing `enable_thinking=False`, absence of per-row EOS/token/truncation diagnostics and permanent rejection of failed cache entries. The official pinned template starts reasoning by default, making output-budget exhaustion a plausible failure mode; it is not reported as an observed experiment result.

Every new attempt records the exact request, decoding/model/parser versions, raw response, raw response with special tokens, parsing or inference error, generated token count, EOS/stop reason, truncation status and batch CUDA statistics. Token counts include EOS and exclude padding after EOS. Unknown counts before generation or from a mock remain null. The parser still rejects fenced JSON, trailing prose, missing/extra/duplicate keys, booleans/floats and nonbinary labels. No thinking-text stripping, output repair into invented labels, fallback predictions or row omission occurs.

Each explicit invocation permits at most two attempts. Invalid output gets a format-only repair; exceptions are also bounded. A later explicit invocation can retry a failed request, appending history and cumulative attempt numbers. Completed valid requests are reused. There is no automatic unbounded loop. Model, prompt, parser, dtype or decoding changes invalidate cache identity and require a separately registered runtime/study.

The notebook always runs the cheap `diagnostics` and bundle stages after smoke, including failed smoke. `generation_attempts.csv` contains raw/error/token details; `generation_diagnostics.json` summarizes invalid JSON, inference errors, truncation, thinking markers and corrupt caches. If smoke stops the notebook, its bundle is already on disk; run the final download cell to retrieve it. Raw dataset/model text is saved to artifacts, never printed in console summaries.

## Independent checkpoint configurations

The generator is configured by a model dictionary, not a hardcoded model class. Allowed loaders are `qwen3_5_text` and `auto_causal_lm`, with pinned 40-character revision, verified license, dtype, attention/backend and explicit `enable_thinking=False`. Source review must cover the selected model/revision/license. Future SocialR1-4B, MET-D-Qwen3-4B or other checkpoints are **not evaluated or assigned guessed repository IDs/revisions** here.

For a future verified checkpoint, create its model JSON and source review, then register an independent manifest/runtime/output:

```bash
python scripts/research/register_phase4.py \
  --generator-config configs/alternative_model.json \
  --source-review-path artifacts/phase4/alternative/source_review.json \
  --manifest-path configs/phase4_alternative_manifest.json \
  --runtime-path configs/phase4_alternative_kaggle.json \
  --output-path artifacts/phase4/alternative_registration
```

The source-review JSON contains `models`, whose values include the exact `model_id`, `revision` and `license`. In the notebook select that dictionary and `MANIFEST_PATH`; use its distinct `OUTPUT_DIR` and cache. Registration derives a separate default output name for non-primary checkpoints. There is no automatic checkpoint substitution, pooling of incomparable cached generations, or hidden-test selection.

## Preservation and execution

`artifacts/archive/phase4_before_qwen35.zip` preserves the old Phase 4 implementation, model registration, lock, notebook and reports. The earlier Phase 1–3 artifacts, CV files, official metric and submission exporter remain unchanged. Current source review, local logs, new registration and preservation hashes are under `artifacts/phase4/qwen35_update/`. The original `artifacts/phase4/` results/review remain historical. Default Kaggle output is now `/kaggle/working/phase4-qwen35`; do not resume the old 1.5B output directory with this model.

Push the reviewed changes manually, set the exact Git SHA in the notebook, mount the official data and enable Internet/GPU. Start in `MODE='smoke'`; inspect the evidence, then switch to `full` with unchanged settings. The existing 15 configurations, group isolation, fixed folds, class-macro metric, selection rules and CSV/ZIP submission contract are preserved. No new experiment scores or competition submissions are claimed.
