# Phase 4: Kaggle research workflow

Implemented; local synthetic/mock verification is recorded in `artifacts/phase4/reliability_audit/eos_v2/local_verification.json`. **No full Phase 4 experiment has run. CUDA, pinned Kaggle installation, corpus-wide structured-output reliability, new CV scores and new submissions remain pending.** Existing Phase 1–3 evidence and `artifacts/submission_best.zip` are preserved.

## Run on Kaggle

1. Upload `notebooks/phase4_research_kaggle.ipynb` and enable Internet plus Tesla T4 GPU. The notebook kernel may be Python 3.13 or newer; the helper installs pinned Python 3.12.13 through uv 0.11.24 and creates an isolated scientific environment. One GPU is used.
2. Select the reviewed source in the settings cell: either set `GIT_REVISION` to your exact manually pushed40-character SHA, or mount `artifacts/phase4/reliability_audit/phase4_source.zip` and set `REPO_ARCHIVE` plus the SHA256 from its JSON receipt. Moving branch names are rejected. Private Git access uses a read-only Kaggle Secret and temporary askpass helper; no credentials enter URLs or artifacts. No push happens automatically.
3. Attach the authorized Kaggle dataset. The supplied paths are already defaults:

   ```text
   /kaggle/input/datasets/viktor7/data-assignment3/data/public_data/train.csv
   /kaggle/input/datasets/viktor7/data-assignment3/data/test.csv
   ```

4. Keep `MODE="smoke"`, `RESUME=True`, and Run All. Source/configuration hashes, actual interpreter, all lock pins and installed requirements, architecture imports, CUDA, data hashes, fixed folds and saved OOF references must pass before model downloads. CPU tests then run before the required two-example GPU smoke. No corpus evaluation or competition predictions occur in smoke mode.
5. Inspect `gpu_smoke.json`, `dependency_preflight.json`, `stages/`, raw-generation diagnostics and peak memory. A failed prepare/smoke stops execution and leaves logs under `/kaggle/working/phase4_logs` and pre-registration failures under `phase4_failures`. Never proceed by manually changing packages or manifests.
6. Set only `MODE="full"` and selected `METHODS`, then Run All again. The same managed interpreter, compatible output identity and completed smoke are reused without reinstalling. Every method requires all registered candidates/folds before selection/export. Download the result bundle after each session.
7. On a new Kaggle session mount the prior result ZIP, set `RESUME_FROM`, and use the same numerical settings/source/GPU. Checkpoint and embedding caches are separate; checkpoint weights are not bundled. No CodaBench/Canvas upload occurs.

The notebook reads `configs/phase4.json`, model JSONs and `configs/environments/kaggle_t4.json`. Runtime and immutable registration snapshots are generated once; do not edit their model definitions in Kaggle. Source acquisition settings are the only required initial setup beyond mounting data. See [the complete engineering audit](../PHASE4_ENGINEERING_AUDIT.md) for verified compatibility, bootstrap policy and remaining GPU checks.

## Fixed methods

| Configurations | Method | Changed factor |
| --- | --- | --- |
| R1-A-k3/k5/k10 | Uniform cosine kNN | Neighbor count |
| R1-B-k3/k5/k10 | Weighted cosine kNN | Nonnegative weighting and neighbor count |
| R1-C | Generative zero-shot | No demonstrations |
| R1-D | Generative random5 | Random fitting-partition demonstrations |
| R1-E | Generative retrieval5 | Semantic fitting-partition demonstrations |
| R2-A | Norm representation Qwen embeddings + LR | Representation only |
| R2-B | Original + norm Qwen embeddings + LR | Added independent feature block |
| R2-C | R1-E + query norm representation | Only added norm hypotheses |
| R3-A | Pragmatic representation Qwen embeddings + LR | Representation only |
| R3-B | Original + pragmatic Qwen embeddings + LR | Added independent feature block |
| R3-C | R1-E + query pragmatic representation | Only added pragmatic hypotheses; no norms |

The immutable preregistration is `configs/registered/phase4_qwen35_reliable_v2_manifest.json`, copied into the output directory before model execution. `configs/phase4_reliable_v2_kaggle.json` is the runtime template. The shared label order, official metric, linear heads, encoder and export functions are reused. C=1, threshold=.5, independent L2 logistic heads, liblinear, max_iter=1000, tol=1e-4. Every original/representation embedding block has unit row norm, equal concatenation weight, no final joint normalization and no learned scaler.

Encoder: `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, Apache 2.0. Original frozen protocol: last nonpadding token, L2, float32, no instruction, max 128 tokens. Structured representations use the same encoder/pooling with a preregistered 1024-token budget. Overlength inputs fail; no silent truncation.

Primary instruction model: `Qwen/Qwen3.5-4B`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Apache 2.0. Use the dedicated `Qwen3_5ForCausalLM` loader for the text backbone; no vision model or processor is instantiated. Transformers 5.26.0 loads the nested text configuration and maps the published multimodal checkpoint's text weights. Missing or mismatched text weights fail explicitly. Generator weights use FP16; the pretrained configuration's BF16 default is overridden. `enable_thinking=False` is passed directly to `apply_chat_template`. Explicit EOS union248044/248046 (base/chat terminators), left padding, greedy decoding, one beam, seed42, SDPA math backend, input budget4096, max512 new tokens; no quantization or external inference APIs. Default generation batch 1, original embedding batch 8, representation embedding batch 2. The CUDA workspace is set to `:4096:8` before subprocess launch. Optional remote/FlashAttention/FLA kernels are disabled or omitted; the DeltaNet reference implementation can be slower. This is a controlled greedy protocol, not a claim that the model card recommends greedy decoding.

The previous1.5B implementation, registration and evidence are retained in `artifacts/archive/phase4_before_qwen35.zip`; previous `artifacts/phase4/` results remain unchanged. The earlier Qwen3.5 update remains under `artifacts/phase4/qwen35_update/`. Current engineering evidence is under `artifacts/phase4/reliability_audit/`; default Kaggle output is `/kaggle/working/phase4-qwen35-reliable-v2`. The earlier registrations remain historical snapshots. Checkpoint pretraining overlap remains unknown. No large checkpoint was downloaded locally.

Exact versions/hashes are in `requirements-phase4.lock.txt`: Torch 2.8.0, Transformers 5.26.0, HFHub 2.6.0, tokenizers 0.23.3, safetensors 0.8.0, required kernels 0.19.1, sklearn 1.7.2 and pip 26.3. All108 Linux/Python 3.12 packages have compatible PyPI wheels whose hashes occur in the lock. The kernels library is required by this Transformers version; `use_kernels=False` and `USE_HUB_KERNELS=0` disable remote/optimized kernels for generator and encoder. No manual uninstall is needed. See the audit for actual CPU test results and limitations; Linux/CUDA clean installation remains pending.

## Validation and failures

All 15 candidates share the saved five grouped folds over 799 rows. The 201 previously inspected rows are excluded from CV and do not provide independent validation. Retrieval indices contain only fitting rows; a query row or any matching near-duplicate group raises before inference. Cosine ties use original row IDs. Random demonstrations use seed42 plus stable query ID and sorted fitting IDs. Weighted voting uses `max(cosine,0)` normalized to sum1; zero total weight falls back to uniform voting. Vote fractions are uncalibrated scores.

Representation prompts contain only text, no labels, demonstrations or unsupported national rules. These label-free caches are separate from label-dependent prediction caches. R2-C/R3-C use exactly the R1-E demonstrations and classification prompt; only query auxiliary hypotheses are added. Pragmatic automatic categories support exploratory slices; they are not human-verified annotations.

Select once by maximum mean fold F1; exact ties favor the existing Qwen hybrid baseline, then preregistered method/configuration order. Method maxima and the global maximum are the same single ranking, with no one-SE filtering. All scores are reused selection diagnostics. Optional nested kNN uses five existing outer folds and four fitting-internal grouped folds to select among six kNN configurations; it estimates only that restricted procedure. Full nested LLM/architecture selection is deferred because it multiplies generation cost. The entire Phase4 selection procedure has no independent performance estimate.

Parsing requires one JSON object with exactly the schema keys; labels must be integer0/1, rejecting booleans/floats/duplicate keys/fences/trailing prose. At most two attempts are made per explicit invocation, with a format-only repair when a previous raw response is available. Model/infrastructure exceptions also use this bounded budget. Resuming a failed request permits another bounded invocation and appends all previous attempts; successful cached requests are reused. The caller does not automatically loop over failed invocations. Remaining failures keep configurations incomplete, with all rows retained and no dummy predictions or incomplete export.

Cache fingerprints explicitly include checkpoint revision/loader/dtype, full request messages and prompt version, chat-template options, decoding configuration, parser version, fitting context and implementation identity. Each attempt saves raw decoded text, text including special tokens, parsing or inference errors, individual generated token count (including EOS, excluding batch padding), EOS/stop reason, truncation status and batch CUDA statistics. Mocks or failures before generation record unavailable counts as null. The `diagnostics` stage creates `generation_attempts.csv` and a compact summary without running a model. An FP16 finite-logits check raises before argmax on NaN/+Inf/all-masked rows, rather than producing spurious decisions.

## Resume and outputs

Save `phase4_artifacts.zip` after each session. Restore only into a new output directory. `RESUME=False` creates a uniquely named fresh directory, whose own completed stages remain reusable. Avoid concurrent writers. Initialization publishes manifest/context/folds atomically; unregistered non-empty attempts are moved intact to a recorded sibling directory. Interrupted environment installs are also preserved.

Mode, enabled methods, relocated fingerprint-verified input/cache paths and source-location labels are operational settings and can resume. Batch sizes, bootstrap resample count and nested-evaluation setting define the execution identity; changing them needs a separate output directory. Model, prompt/parser, generation limits, dependency/source changes require a new scientific registration and source snapshot. Restore verifies request/config fingerprints, content signatures and complete row/fold/group/label alignment. A verified change of source location does not alter scientific contents.

For checkpoint-offline replay mount exact HF snapshots in a writable cache and set `CHECKPOINT_CACHE`/`HF_HUB_OFFLINE`. Python/tool/dependency bootstrap still needs Internet unless the exact previously installed `/kaggle/working/phase4-runtime` tree is restored. The obsolete `OFFLINE_REPO`, `VENV_DIR` and manual package-upgrade workarounds are no longer used.

Useful stage commands, on Kaggle with `PYTHONPATH=src` and the generated runtime configuration:

```bash
/path/to/managed/env/bin/python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage prepare
/path/to/managed/env/bin/python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage smoke
/path/to/managed/env/bin/python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage retrieval --full
/path/to/managed/env/bin/python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage cultural_norms --full
/path/to/managed/env/bin/python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage pragmatics --full
/path/to/managed/env/bin/python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage finalize --full
```

Use `--folds 0` or `--configs R1-E` to schedule a subset; selection waits for completeness. The final report and bundle stages are read-only with respect to models and can run without `--full`. CLI configs normally keep `resume=true`; use a new output directory for a fresh study.

Each method directory contains its protocol, prompts, registry, fold records, OOF predictions, diagnostics, retrieved neighbors, generation snapshots where applicable, errors, frozen choice and final prediction/provenance files. Global outputs include `all_runs_summary.csv`, `controlled_comparisons.json`, `comparison_report.md`, `global_selection.json`, `plots/`, `GROK_HANDOFF.md`, hardware, actual dependency freeze and the consolidated ZIP. Raw per-row request/response caches are included in the bundle when stored under the default output cache; keep custom generation cache locations under the output directory too.

Analysis reports mean/SD fold F1, per-culture and per-class metrics, confusion counts, exact match, Hamming loss, unanimity, positive-label count, character-length and model-generated category slices. It saves corrected/new/shared errors versus the strongest existing hybrid, group-aware paired bootstrap intervals, neighbor similarity/agreement diagnostics, direct-parent contrasts and stable original examples. Intervals are descriptive after selection. Binary LLM decisions have no invented probabilities. Timings include uncached work and are affected by shared caches; prior CPU/MPS timings are not matched Kaggle benchmarks. CUDA allocated/reserved memory is recorded for generation and encoder stages.

Successfully completed methods produce `retrieval_submission.zip`, `cultural_norms_submission.zip` and `pragmatics_submission.zip`, plus a `submission.zip` alias inside each method directory. They are experimental candidates even if below baseline. The existing exporter reopens each one-member ZIP and checks1,000 raw texts/order and five binary integers. The global recommendation can remain the earlier Qwen hybrid. No new Phase4 ZIP exists yet.

## Scientific sources and limitations

- [Jaggi et al., EMNLP2024](https://aclanthology.org/2024.emnlp-main.1221/): individual-annotator history/demographics and ICL/embedding methods. Our use of fitting examples with five aggregated targets is an adaptation; there are no individual histories or demographic features. No official implementation repository has been verified.
- [NormAd, NAACL2025](https://aclanthology.org/2025.naacl-long.120/) and [official source at ccdb496](https://github.com/Akhila-Yerukola/NormAd/tree/ccdb4961b5c73c223cfbfa8a99be0f27c17702d4): inspected `src/response_collection/run_model_inference.py`, `conf/prompts/prompts.yaml` and the paper's context levels and ternary judgments. Our representation extraction has neither provided validated norms nor the original acceptability task. NormAd is a reference only; its dataset was not fetched or used.
- [COBRA Frames, FindingsACL2023](https://aclanthology.org/2023.findings-acl.392/) and [official prompt source at f2c33af](https://github.com/XuhuiZhou/cobra-frames/blob/f2c33affef77d2dcddb897e6c9082de711bc9ece/sbf_modeling/prompt_templates.py): intent, target, power, implication and effects motivate the new schema. We do not train on COBRACORPUS, import its demonstrations or invent missing speaker context.
- [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html), [pinned encoder card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/README.md), [pinned instruction card](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/README.md) and [Transformers generation documentation](https://huggingface.co/docs/transformers/main_classes/text_generation) support implementation choices. Own exact search needs no vector database or Sentence Transformers runtime dependency.

The current model/source review is `artifacts/phase4/qwen35_update/source_review.json`; original literature and competition checks remain in `artifacts/phase4/source_review.json`. The source cache is local and ignored by Git. There was no existing `PHASE4_RESEARCH_METHODS.md`. No external downstream labeled dataset, external inference service or test-text lookup was used. Pretraining overlap remains unknown. Owner permission for pretrained models is documented; independent competition-specific external-model/AI-assistance rules, official scoring-code parity, template access and a public authorized download URL remain unresolved. Student review and required disclosure remain necessary.

## Estimated resources, not benchmarks

A16 GB T4 is the intended target with generator batch 1, FP16 and SDPA math. Parameter storage alone is roughly8 GB for the 4B model, plus activations, KV/recurrent state and CUDA workspace; the frozen encoder is released before generator loading. Native BF16 is not selected on T4 (SM7.5); the runner checks that the installed CUDA wheel includes sm_75. The initial guard requires 18 GiB free disk and 24 GiB RAM when checkpoints/environment are missing; after installation it requires 9 GiB estimated checkpoint space plus2 GiB scratch, adjusted for complete cached checkpoints. Compressed Linux wheels total about 3.78 GiB; installed sizes and peak scratch vary. A larger disk budget is preferable. These are estimates, not measured T4 peak usage or a promise of fit. The required Kaggle smoke records actual model class/dtype/GPU/capability, finite checks, JSON validity and peak allocated/reserved memory. Full T4 weights/inference and Kaggle Run all are still pending.

The CV request count remains5,593 first-attempt generations (3,995 classification queries +1,598 label-free representations), plus up to roughly5,000 final-generation calls depending on selected methods. Per-invocation retries can double calls; explicit resumed invocations add work and retain their history. Throughput has not been measured for this model/backend, so the earlier1.5B timing assumptions are not reused. Run methods separately, save bundles and schedule from measured Kaggle smoke/batch timing. No Transformer training is part of Phase4.

Local verification commands:

```bash
python -m pytest -q
python scripts/notebooks/build_phase4.py
python scripts/research/verify_phase4.py
```

The current CPU validation covers Python 3.12.13 with the pinned direct dependencies and applicable transitive lock constraints, plus Python 3.14.6. Tiny random FP16 Qwen3.5 forward/generation, full-to-text weight loading and the existing synthetic embedding helper are tested without pretrained weights. The exact pinned tokenizer/template was additionally checked on two fabricated texts for all three schemas; this validates formatting and synthetic token budgets, not corpus generation quality. Actual test counts, commands and preservation evidence are recorded in the engineering audit and `artifacts/phase4/reliability_audit/`.
