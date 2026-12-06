# Phase 4: Kaggle research workflow

Implemented; local synthetic/mock verification is recorded in `artifacts/phase4/local_verification.json`. **No full Phase 4 experiment has run. CUDA, pinned Kaggle installation, corpus-wide structured-output reliability, new CV scores and new submissions remain pending.** Existing Phase 1–3 evidence and `artifacts/submission_best.zip` are preserved.

## Run on Kaggle

1. Review `git status --short` and `git diff --stat`. The working tree also contains the earlier requested cleanup; it has not been committed by this agent. Commit the reviewed implementation and required artifacts, then push them yourself. The notebook cannot clone unpushed changes.
2. Upload `notebooks/phase4_research_kaggle.ipynb` to Kaggle. Enable Internet and a GPU. Use a Linux Python 3.11/3.12 image. The notebook creates an isolated virtual environment and installs the complete hash-locked Linux dependency graph, avoiding conflicts with preinstalled vision/audio libraries. One GPU is used; additional GPUs are not combined.
3. Set `GIT_REVISION` to your pushed commit SHA. `main` is convenient initially, but it can move; the notebook resolves and records the actual SHA before execution. For a private repository, enable `PRIVATE_REPO` and add a read-only `GITHUB_TOKEN` Kaggle Secret. Credentials are passed through a temporary askpass helper, never written into repository URLs or artifact configuration.
4. Mount authorized official train/test CSVs and set their paths. Alternatively enable `USE_REPOSITORY_DATA` only if using the copies in your repository is permitted. No direct public data-download URL is verified; acquire the files manually from the authenticated competition Files / Starting Kit. Do not mount external training datasets.
5. Keep `MODE="smoke"` for the first Run all. This checks registration, hashes, folds, saved baseline OOF, dependencies, CPU tests and two synthetic examples on GPU. It does not evaluate the corpus or generate a competition submission.
6. Review `gpu_smoke.json`. Keep the same settings, set `MODE="full"`, and run the desired method cells. The CLI additionally requires `--full` and checks for Kaggle/CUDA. You can enable one method at a time; each has its own resumable folds. A method needs every registered configuration/fold before selection.
7. The final cells compare results, freeze each completed method, refit on all 1,000 training rows and generate test predictions. Download `phase4_artifacts.zip` and the separate candidate ZIPs. No upload to CodaBench, Canvas or GitHub occurs.

Typical manual Git sequence, **after reviewing all staged files**, is `git add <reviewed paths>`, `git commit -m "Add Phase 4 Kaggle research workflow"`, `git push origin <branch>`, then `git rev-parse HEAD`. Required tracked material includes `src/`, `tests/`, `scripts/`, `configs/`, `requirements-phase4.txt` and `requirements-phase4.lock.txt`, the notebook, existing Phase 1 split/Phase 3 CV split, referenced Phase 2/3 configurations and OOF NPZs. Include the prior cleanup helpers/archive metadata needed by existing tests. The previous tracked reference artifacts are already in the repository. Do not force-add model caches, secrets or downloaded paper caches. No push has been executed here.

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

The immutable preregistration is `configs/phase4_manifest.json`, copied into the output directory before model execution. `configs/phase4_kaggle.json` is the runtime template. The shared label order, official metric, linear heads, encoder and export functions are reused. C=1, threshold=.5, independent L2 logistic heads, liblinear, max_iter=1000, tol=1e-4. Every original/representation embedding block has unit row norm, equal concatenation weight, no final joint normalization and no learned scaler.

Encoder: `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, Apache2.0. Original frozen protocol: last nonpadding token, L2, float32, no instruction, max 128 tokens. Structured representations use the same encoder/pooling with a preregistered 1024-token budget. Overlength inputs fail; no silent truncation.

Primary instruction model: `Qwen/Qwen3.5-4B`, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Apache2.0. Use the dedicated `Qwen3_5ForCausalLM` loader for the text backbone; no vision model or processor is instantiated. Transformers5.26.0 loads the nested text configuration and maps the published multimodal checkpoint's text weights. Missing or mismatched text weights fail explicitly. All runtime weights use FP16; the pretrained configuration's BF16 default is overridden. `enable_thinking=False` is passed directly to `apply_chat_template`. Left padding, greedy decoding, one beam, seed42, SDPA math backend, input budget4096, max512 new tokens; no quantization or external inference APIs. Default generation batch1, original embedding batch8, representation embedding batch2. The CUDA workspace is set to `:4096:8` before subprocess launch. Optional remote/FlashAttention/FLA kernels are disabled or omitted; the DeltaNet reference implementation can be slower. This is a controlled greedy protocol, not a claim that the model card recommends greedy decoding.

The previous1.5B implementation, registration and evidence are retained in `artifacts/archive/phase4_before_qwen35.zip`; previous `artifacts/phase4/` results remain unchanged. The updated registration/evidence live under `artifacts/phase4/qwen35_update/`, and default Kaggle outputs under `/kaggle/working/phase4-qwen35`. Checkpoint pretraining overlap remains unknown. No large checkpoint was downloaded locally.

Exact package versions/hashes are in `requirements-phase4.lock.txt` (including Transformers5.26.0, Torch2.8.0, HFHub2.6.0, tokenizers0.23.3, safetensors0.8.0). Linux dependency resolution was verified for Python3.11 and constrained3.12. An isolated macOS Python3.11 environment with those direct pins passed the full test suite, including a real tiny FP16 Qwen3.5 forward/generation, multimodal-to-text weight loading and the unchanged embedding helper. This does not verify complete weights on a CUDA T4; see [Qwen3.5 verification details](phase4_qwen35.md).

## Validation and failures

All 15 candidates share the saved five grouped folds over 799 rows. The 201 previously inspected rows are excluded from CV and do not provide independent validation. Retrieval indices contain only fitting rows; a query row or any matching near-duplicate group raises before inference. Cosine ties use original row IDs. Random demonstrations use seed42 plus stable query ID and sorted fitting IDs. Weighted voting uses `max(cosine,0)` normalized to sum1; zero total weight falls back to uniform voting. Vote fractions are uncalibrated scores.

Representation prompts contain only text, no labels, demonstrations or unsupported national rules. These label-free caches are separate from label-dependent prediction caches. R2-C/R3-C use exactly the R1-E demonstrations and classification prompt; only query auxiliary hypotheses are added. Pragmatic automatic categories support exploratory slices; they are not human-verified annotations.

Select once by maximum mean fold F1; exact ties favor the existing Qwen hybrid baseline, then preregistered method/configuration order. Method maxima and the global maximum are the same single ranking, with no one-SE filtering. All scores are reused selection diagnostics. Optional nested kNN uses five existing outer folds and four fitting-internal grouped folds to select among six kNN configurations; it estimates only that restricted procedure. Full nested LLM/architecture selection is deferred because it multiplies generation cost. The entire Phase4 selection procedure has no independent performance estimate.

Parsing requires one JSON object with exactly the schema keys; labels must be integer0/1, rejecting booleans/floats/duplicate keys/fences/trailing prose. At most two attempts are made per explicit invocation, with a format-only repair when a previous raw response is available. Model/infrastructure exceptions also use this bounded budget. Resuming a failed request permits another bounded invocation and appends all previous attempts; successful cached requests are reused. The caller does not automatically loop over failed invocations. Remaining failures keep configurations incomplete, with all rows retained and no dummy predictions or incomplete export.

Cache fingerprints explicitly include checkpoint revision/loader/dtype, full request messages and prompt version, chat-template options, decoding configuration, parser version, fitting context and implementation identity. Each attempt saves raw decoded text, text including special tokens, parsing or inference errors, individual generated token count (including EOS, excluding batch padding), EOS/stop reason, truncation status and batch CUDA statistics. Mocks or failures before generation record unavailable counts as null. The `diagnostics` stage creates `generation_attempts.csv` and a compact summary without running a model. An FP16 finite-logits check raises before argmax on NaN/+Inf/all-masked rows, rather than producing spurious decisions.

## Resume and outputs

Save `phase4_artifacts.zip` after each session. Mount it next time and set `RESUME_FROM` to the ZIP or extracted directory. The notebook restores it only into a new output directory. Set `RESUME=True`, use the exact commit/runtime/package versions and GPU type, and select the remaining method(s). `RESUME=False` creates a timestamped fresh study; that study still reuses its own completed rows/folds between notebook stages. Avoid concurrent writers to the same output directory.

Resume verifies request/config fingerprints, content signatures, prediction hashes and original row/fold/group/label alignment. Changing batch sizes/decoding/commit/checkpoints changes runtime identity and requires a separate output directory. Model and embedding caches are omitted from the bundle; optionally preserve the HF cache separately in a private Kaggle dataset. For offline replay mount the exact snapshots in a Hugging Face cache, use a writable copy as `CHECKPOINT_CACHE`, set `HF_HUB_OFFLINE=True`, supply `OFFLINE_REPO`, and preinstall the hash-locked dependencies before disabling installation. Set `VENV_DIR` to that environment, or `None` for an already compatible interpreter. The existing encoder uses Hugging Face cache layout; an arbitrary directory of unverified weights is not accepted as a revision substitute.

Useful stage commands, on Kaggle with `PYTHONPATH=src` and the generated runtime configuration:

```bash
python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage prepare
python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage smoke
python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage retrieval --full
python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage cultural_norms --full
python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage pragmatics --full
python -m toxicity.phase4.runner --config /kaggle/working/phase4_runtime.json --stage finalize --full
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

A16GB T4 is the intended target with generator batch1, FP16 and SDPA math. Parameter storage alone is roughly8GB for the4B model, plus activations, KV/recurrent state and CUDA workspace; the frozen encoder is released before generator loading. Native BF16 is not selected on T4 (SM7.5); the runner checks that the installed CUDA wheel includes sm_75. Budget at least20–30GB disk for packages/checkpoints/evidence. These are estimates, not measured T4 peak usage or a promise of fit. The required Kaggle smoke records actual model class/dtype/GPU/capability, finite checks, JSON validity and peak allocated/reserved memory. Full T4 weights/inference and Kaggle Run all are still pending.

The CV request count remains5,593 first-attempt generations (3,995 classification queries +1,598 label-free representations), plus up to roughly5,000 final-generation calls depending on selected methods. Per-invocation retries can double calls; explicit resumed invocations add work and retain their history. Throughput has not been measured for this model/backend, so the earlier1.5B timing assumptions are not reused. Run methods separately, save bundles and schedule from measured Kaggle smoke/batch timing. No Transformer training is part of Phase4.

Local verification commands:

```bash
python -m pytest -q
python scripts/notebooks/build_phase4.py
python scripts/research/verify_phase4.py
```

Local CPU tests now cover an isolated CPython3.11.15 environment with the direct Phase4 pins, in addition to the earlier Python3.14 environment. The complete hashed dependency graph was resolved with uv0.11.24 for Linux/Python3.11, and the same versions successfully resolved as constraints for Python3.12. This is metadata-only resolution, not an installation. A clean CUDA installation and real notebook Run all remain pending. The notebook must record their actual outcomes on Kaggle.
