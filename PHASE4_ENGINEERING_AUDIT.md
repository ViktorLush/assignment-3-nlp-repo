# Phase 4 engineering audit

> Superseded as an execution design. The runner no longer bootstraps a second Python or requires a registered manifest. Current instructions are `docs/phase4.md`. This file remains the record of the compatibility investigation that produced the pinned model revisions, the EOS-token fix and the requirements list.



## Inspection before changes

Starting revision: `b5ed17df5a8f87998cb06f4a1257b56b2fd6e980`. The working tree was clean. Read AGENTS.md, both assignment PDFs, dataset README, Phase 4 protocol/reports, configs, notebook builder, registration/verification tools, generator, embedding helper, retrieval, lifecycle and tests. No pyproject.toml exists; pytest.ini defines the local source path.

The earlier Qwen3.5 update already pinned its checkpoint, installed Transformers 5.26.0, used the dedicated text loader and disabled thinking. It already recorded generation/token/EOS diagnostics, rejected invalid predictions, retried failures in bounded invocations, set CuBLAS workspace and restored the Phase 2 test. These are retained, not presented as newly discovered GPU successes.

The remaining systemic problems were identified before implementation:

| Failure | Root cause | Required correction |
| --- | --- | --- |
| Python 3.13 kernel rejected | Kernel executable selected the experiment interpreter | Bootstrap exact managed Python 3.12 independently of kernel |
| Architecture/dependency drift | Model and runtime dictionaries copied across notebook, protocol and manifests | Authoritative config, generated snapshots and aggregate dependency preflight |
| Optional kernels import failure | Inherited environment allowed unrelated optional packages | Isolated environment with explicit backend/package policy |
| Checkpoint mismatch | Notebook overrode generated runtime with a second model dictionary | Notebook consumes validated registered configuration |
| Dependency mismatch found one at a time | Runner raised on first direct check, after creating Study | Aggregate full lock/metadata/import/CUDA checks before Study |
| Half-initialized output rejected | Manifest/context/splits written in separate steps | Atomic initialization, recovery and preserved quarantine |
| Resume rejected operational edits | Undifferentiated runtime fingerprint included paths/source label | Explicit scientific, execution and operational identities |
| Different source revisions | Moving main and weak offline-source validation | Pinned source receipt plus complete source fingerprint checks |
| Failed generation permanently reused | Previously fixed; raw evidence still absent | Retain strict parsing, bounded recoverable retries and diagnostics |

Existing scientific results and historical registrations must remain unchanged. The pre-edit source snapshot is `artifacts/archive/phase4_before_reliability.zip`; the original scientific-file hashes and initial findings are under `artifacts/phase4/reliability_audit/`. New implementation requires a new registration, not replacement of the earlier manifest.

Implementation, exact validation results and Kaggle instructions are recorded below when completed. Physical T4 inference and clean Kaggle Run all remain unverified until actual execution evidence exists.

## Implemented compatibility contract

`configs/phase4.json` is the editable entry point. It references model JSONs and `configs/environments/kaggle_t4.json`, and defines generation budgets, embedding/retrieval settings and runtime defaults. Shared linear-head parameters and threshold continue to come from `src/toxicity/models.py`; no duplicate classifier implementation was introduced. Runtime templates and registrations are generated snapshots. The notebook consumes the contract and exposes source selection, official paths, mode/methods and resume settings, not model/version dictionaries.

The current immutable registration is **`configs/registered/phase4_qwen35_reliable_v2_manifest.json`**, with runtime **`configs/phase4_reliable_v2_kaggle.json`** and default output **`/kaggle/working/phase4-qwen35-reliable-v2`**. Fifteen candidates, group-isolated five folds over 799 rows, original 201-row exclusion, prompts, metrics, fitting-only retrieval, OOF selection/uncertainty and submission format remain unchanged. No new CV score is claimed.

### Interpreter and dependencies

- Managed **CPython 3.12.13**, independent of the notebook kernel. Pinned infrastructure tool: **uv 0.11.24**, hash-checked in a separate tool environment. Its official managed-build catalog contains3.12.13 for Linux x86_64 and macOS arm64;3.12.15 is absent. An initial unavailable-version attempt is retained in `python312_install.log`, followed by the successful supported installation. The reported historical 3.12.15 workaround used an unspecified uv build; it is not assumed reproducible with this pinned tool.
- Scientific environment: **Torch 2.8.0, Transformers 5.26.0, huggingface-hub 2.6.0, kernels 0.19.1, tokenizers 0.23.3, safetensors 0.8.0, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, sklearn 1.7.2, pip 26.3**. The complete108-package Linux lock includes CUDA 12.8 runtime libraries and Triton 3.4.0. All prior scientific package pins were retained; pip is newly explicit, avoiding an unpinned uv seed installation.
- Important correction to earlier prose: **kernels is a mandatory dependency of Transformers 5.26.0**, not a package that can be uninstalled. Official metadata requires `kernels>=0.19.1,<0.20`; this graph pins0.19.1. CPU model imports/forward/generation work with that pair. The previous5.7.0 error does not justify removing a required library from the current graph.
- Remote/optimized execution is disabled through both `use_kernels=False` on the generator and **`USE_HUB_KERNELS=0` before imports in every experiment process**, covering the existing AutoModel encoder too. FlashAttention, FLA and causal-conv optional packages are excluded. Accelerate and Sentence Transformers are not used; the pipeline neither requires nor installs their optional extras.
- The kernel creates only the small uv tool environment. uv creates the exact managed interpreter without `--seed`, then installs the full hash-locked graph including pip. `pip check` and aggregate lock/installed-metadata validation run before model downloads. Existing environments are reused by Python/infrastructure/lock identity; incompatible or partial environments are preserved rather than mixed into a new install.

Official evidence: [Transformers 5.26 metadata](https://pypi.org/pypi/transformers/5.26.0/json), [kernels 0.19.1 metadata](https://pypi.org/pypi/kernels/0.19.1/json), [Torch 2.8 metadata](https://pypi.org/pypi/torch/2.8.0/json), [uv installation guidance](https://docs.astral.sh/uv/guides/install-python/). Machine-readable metadata and wheel hashes are in `package_metadata.json`, `python_build_metadata.json` and `linux_wheel_verification.json` under the audit evidence directory. Every one of 108 pins has a compatible Python 3.12/Linux x86_64 wheel whose SHA256 occurs in the lock. Compressed wheel downloads total4,062,878,466 bytes (about 3.78 GiB); this is not installed or peak scratch size. Linux CUDA installation itself remains unexecuted locally.

### Models, stopping and structured output

Generator: **Qwen/Qwen3.5-4B**, exact revision **851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a**, Apache 2.0. Dedicated `Qwen3_5ForCausalLM`, text-only language weights, FP16, batch 1, SDPA math, left padding, greedy decoding, explicit `enable_thinking=False`, input 4096/output 512 tokens and two attempts per explicit invocation. No quantization or external inference API. Encoder remains **Qwen/Qwen3-Embedding-0.6B**, revision **97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3**, float32, last nonpadding pooling/L2 normalization, original 128/representation1024-token budgets. Generator and encoder are loaded sequentially. Unsupported or incomplete text weights fail explicitly.

A minimal **actual pinned-tokenizer check** uncovered an additional real configuration mismatch: nested text EOS is248044 (`<|endoftext|>`, also padding), whereas chat tokenizer EOS is248046 (`<|im_end|>`). The pinned `generation_config.json` URL returns404, so the text loader cannot rely on that file to replace its base EOS. The old code could continue after a chat answer terminator. This is a plausible contributor to prior malformed JSON, not a proven diagnosis: no raw outputs from those failed Kaggle runs were supplied.

V2 explicitly supplies the union of tokenizer, generation-config and model-config EOS IDs to `generate`, and uses the same IDs for token counts, stopping and truncation diagnostics. A tiny real model regression forces a chat EOS different from the model EOS and verifies immediate termination; the mocked CUDA adapter also verifies explicit EOS forwarding. The EOS policy is in model/decoding/cache identity. **This decoding correction received a new registration**; V1's immutable manifest/runtime and 137-test verification remain in place, and its complete pre-correction source/configuration snapshot is `artifacts/archive/phase4_reliability_before_eos.zip`.

Only tokenizer/config/template files were downloaded for the minimal check; no pretrained model weights. On two fabricated texts, template inputs measured165/218/262 tokens for labels/norms/frames; synthetic valid response fixtures measured33/42/92 tokens. The pinned template explicitly closes the thinking block with `enable_thinking=False`. These fixtures fit registered budgets but do **not** establish sufficient limits for arbitrary generated responses. Full inference/JSON reliability remains pending. Details: `tokenizer_smoke.json`, `tokenizer_eos_audit.json` and the saved command/log.

Strict parsing still rejects duplicate/missing/extra keys, nonbinary values, booleans/floats, fenced JSON and trailing prose. No output is fabricated or silently dropped. Per-attempt raw/special-token text, errors, counts, EOS, truncation and timing remain persisted. A later explicit invocation can retry a failed cache entry with another bounded budget; successful entries are reused. The full request, model/revision, prompt/parser, decoding, source/dependency and fitting context participate in identity. Embedding cache specs now also carry the study identity. No tokenizer-dependent truncation or corpus-dependent tuning was introduced.

Official model evidence: [pinned generator](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a), [text-only model documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5), [pinned encoder](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3).

### Registration, initialization and resume

| Change | Required action |
| --- | --- |
| Smoke → full, enabled method subset, relocated hash-identical inputs or compatible cache/source locations | Resume same output; log operational history |
| Generation/embedding batch sizes, bootstrap resample count, nested-evaluation flag, or actual Python/CUDA/GPU environment | New execution directory; same science may be reused |
| Checkpoint, source/dependency fingerprints, prompt/parser, generation limit/stopping policy or candidates | New immutable scientific registration and source snapshot |

Source snapshots record complete source/tests/configuration fingerprints, lock/spec/review hashes, datasets/folds, models, prompts and candidates. They identify the base Git commit and modified-worktree status honestly; a snapshot is not misrepresented as existing at an unpushed commit. Actual executions record the exact fetched commit or verified archive identity. Git branch names are rejected. The notebook verifies its embedded manifest SHA and full source inventory before bootstrap imports/ML downloads. The source ZIP carries no official corpus CSVs or model weights.

Study initialization validates runtime/model/data/folds/references before publishing output. Manifest, context and copied folds are staged in a sibling and renamed atomically. Incomplete staging survives interruption. Legacy manifest-only initialization can recover its missing context/split safely; ambiguous results without context require separate output. A non-empty unregistered output is preserved intact in a recorded sibling quarantine. Existing registered evidence is never silently replaced. A registration missing only its runtime snapshot can recover that file after source verification without replacing its manifest.

Stages record running/completed/incomplete/failed markers and failure traces. Pre-registration errors go outside the output directory so they cannot poison initialization. Diagnostics/bundling do not construct Study or load models, allowing failure recovery. A failed prepare/smoke stops Run All and expensive CLI stages additionally require full mode, explicit `--full`, Kaggle CUDA and matching successful GPU smoke. Completed smoke can be reused with compatible runtime/hardware. No concurrent writers are supported.

Resource checks distinguish initial installation, missing/partial checkpoints and cached complete shards. They require18 GiB initial free disk and 24 GiB RAM when needed; post-install headroom estimates include 9 GiB checkpoint storage plus2 GiB scratch. A partial checkpoint index does not count as complete cache. CUDA visibility selects one card. T4 native BF16 is avoided; capability, wheel sm_75 support and actual peak memory are checked/reported on Kaggle. These conservative checks cannot guarantee a 4B model's peak memory fit. Estimates, kernel speed and throughput remain unmeasured on T4.

## Files changed

- Authoritative configuration: `configs/phase4.json`, `configs/models/{qwen35,qwen_embedding}.json`, `configs/environments/{kaggle_t4.json,bootstrap.lock.txt}`. Generated V1/V2 manifests and runtime templates are retained separately.
- Environment: `requirements-phase4.txt`, `requirements-phase4.lock.txt`; new `src/toxicity/phase4/{configuration,dependencies,kaggle,lifecycle}.py`.
- Pipeline: `protocol.py`, `study.py`, `runner.py`, `generation.py`; shared metric, data, export, embedding and linear-model implementations remain unchanged.
- Tools: `scripts/research/{register_phase4,verify_phase4,package_phase4}.py`, `scripts/notebooks/build_phase4.py`, generated `notebooks/phase4_research_kaggle.ipynb`.
- Tests: existing `tests/test_phase4.py`, `tests/test_phase4_qwen35.py`, new `tests/test_phase4_reliability.py`. Phase2 test remains enabled and unchanged this turn.
- Durable rules/docs: `AGENTS.md`, `docs/phase4.md`, this audit. `artifacts/cleanup/manifest.json` received only an authorized source-pointer follow-up for AGENTS, with its old bytes archived. Earlier experiment manifests/results/ZIPs were not rewritten.

## Validation and remaining work

Executed commands and exact final results are recorded below after the final verification. Unit tests cover Python 3.13→managed3.12 orchestration/reuse, failed environment recovery, aggregate dependency validation, mandatory kernels policy, configuration/model matching, custom manifests, source/data/fold hashes, safe archive extraction, partial registration, interrupted/unregistered outputs, compatible/incompatible resume, smoke-to-full identity, stage failures, bounded generation/cache invalidation, parsers, real tiny model loading/stopping, embedding pooling, retrieval isolation, metrics and submission round trips. No local corpus fitting, generation, full embeddings or pretrained inference was executed.

The original pre-audit514-file ledger is verified, with 513 files unchanged in place and the one authorized cleanup metadata update preserved in the pre-audit archive. Original historical source pointers are separately checked against their archives. Finder `.DS_Store` differences are explicitly recorded and excluded from scientific preservation, not treated as model evidence. The three historical submission ZIPs are reopened and validated against all 1000 original test strings and ordered binary labels. The best completed-model ZIP remains unchanged; no new Phase4 submission is claimed.

Remaining real checks: Linux/CUDA clean install and `pip check`; actual driver/wheel/model imports; complete pinned Qwen3.5-4B FP16 inference and memory fit on a physical T4; six synthetic smoke generations plus encoder execution; clean Kaggle Run All; corpus-wide JSON failure/truncation rates, throughput, CV and final inference. A mock/import/tiny CPU success is never labeled GPU readiness. Course template access, official scorer parity and independent course/competition assistance rules remain unresolved as before; no competition submission was made.

## Exact Kaggle use

1. Upload the generated notebook. Enable Internet and Tesla T4 GPU; the kernel version does not need changing.
2. Select either an exact manually pushed Git SHA in `GIT_REVISION`, **or** attach `artifacts/phase4/reliability_audit/phase4_source.zip` as a private Kaggle input and set `REPO_ARCHIVE` to its actual mounted path plus `REPO_ARCHIVE_SHA256` from `phase4_source.json`. Keep the supplied source and generated notebook together. No automatic push occurs.
3. Attach the official dataset. Defaults are already `/kaggle/input/datasets/viktor7/data-assignment3/data/public_data/train.csv` and `/kaggle/input/datasets/viktor7/data-assignment3/data/test.csv`.
4. Keep `MODE="smoke"`, `RESUME=True`, and Run All. Review `dependency_preflight.json`, `gpu_smoke.json`, actual EOS/dtype/finite checks and peak allocated/reserved memory. If any gate fails, inspect the saved log; do not patch packages/manifests between cells.
5. Set `MODE="full"` with selected registered methods and Run All again. Environment and compatible completed work are reused. Preserve/download the evidence ZIP after each session; source/weights are separate from generation caches.
6. On another session, mount the prior result bundle, set `RESUME_FROM`, and keep source, numerical settings and GPU type consistent. Final exports use the existing strict competition format. Uploads remain the student's action.

## Final executed checks

| Check | Actual result |
| --- | --- |
| /tmp/assignment3-phase1-clean/bin/python -m pytest -q | 138 passed in 14.07s |
| /tmp/assignment3-phase4-reliability-tests/bin/python scripts/research/verify_phase4.py | 138 passed in 13.03s |
| PHASE4_TRAIN_PATH=<official train> PHASE4_TEST_PATH=<official test> PYTHONPATH=<extracted source>/src /tmp/assignment3-phase4-reliability-tests/bin/python -m pytest -q | 138 passed in 12.37s |
| /tmp/assignment3-phase4-reliability-tests/bin/python -m pip check | No broken requirements found. |
| ruff check changed Python sources --select F401,F811,F821,I; git diff --check | All checks passed; no whitespace errors |

The archive test ran from a safely extracted source tree with no corpus CSVs inside it; official inputs were supplied through explicit environment paths. All138 tests passed with no skips/deselections in each final full run. Earlier targeted development logs contain temporary test selections before registration; no test was permanently excluded.

Upload-ready source ZIP: `artifacts/phase4/reliability_audit/phase4_source.zip` (85 files). SHA256: `88397c158284b5b0f11f71bd5b8784b860bbabbcc0991b2a137a6c127e39e30c`. It contains no pretrained weights or official corpus CSVs. The notebook and source registration agree, and all51 source/test/tool fingerprints were checked after extraction.

Final machine-readable evidence: `artifacts/phase4/reliability_audit/eos_v2/final_verification.json`; actual test logs, saved-reference replay, preservation and reopened-submission checks are adjacent. The completed-model submission SHA256 remains `4cd14317f3294977fe7a63ff70bf7b57bafb3c03643e6b3edb5018c3145a3fd0`. **Physical T4 readiness remains unverified.**
