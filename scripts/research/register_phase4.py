"""Freeze Phase 4 before any full experiment. No downloads or model execution."""

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from toxicity.data import CULTURES, sha256
from toxicity.phase4.generation import generation_spec
from toxicity.phase4.prompts import prompt_spec
from toxicity.phase4.protocol import (
    ENCODER,
    GENERATOR,
    REFERENCES,
    SPLIT_SHA,
    TEST_SHA,
    TRAIN_SHA,
    candidates,
    implementation_hash,
)
from toxicity.utils import read_json, utc_now, write_json


def register(
    root=ROOT,
    *,
    replace=False,
    generator_config=None,
    manifest_path="configs/phase4_manifest.json",
    runtime_path="configs/phase4_kaggle.json",
    output_path="artifacts/phase4/qwen35_update",
    source_review_path="artifacts/phase4/qwen35_update/source_review.json",
):
    root = Path(root)
    path = root / manifest_path
    if path.exists() and not replace:
        raise ValueError(
            "Manifest already registered. Use a new study for experimental changes; --replace is development-only before full execution."
        )
    output = root / output_path
    if any((output / name).exists() for name in ("gpu_smoke.json", "run_context.json")):
        raise ValueError(
            "Study execution already initialized; do not overwrite its registration"
        )
    generator = read_json(generator_config) if generator_config else GENERATOR
    if not re.fullmatch(r"[0-9a-f]{40}", generator.get("revision", "")):
        raise ValueError("An exact 40-character checkpoint revision is required")
    if generator.get("loader") not in (
        "qwen3_5_text",
        "auto_causal_lm",
    ) or not generator.get("license"):
        raise ValueError("Specify an approved text loader and verified model license")
    if generator.get("enable_thinking") is not False:
        raise ValueError("Phase4 generation requires explicit enable_thinking=False")
    review = read_json(root / source_review_path)
    if not any(
        all(
            model.get(k) == generator.get(k)
            for k in ("model_id", "revision", "license")
        )
        for model in review["models"].values()
    ):
        raise ValueError(
            "Selected generator is not covered by the pinned source/license review"
        )
    references = {}
    for phase, identifier in REFERENCES.values():
        for folder, ext in (("configurations", "json"), ("predictions", "npz")):
            p = root / f"artifacts/{phase}/{folder}/{identifier}.{ext}"
            references[str(p.relative_to(root))] = sha256(p)
    manifest = dict(
        registered_before_full_execution_at_utc=utc_now(),
        seed=42,
        cultures=list(CULTURES),
        train_sha256=TRAIN_SHA,
        test_sha256=TEST_SHA,
        split_sha256=SPLIT_SHA,
        group_sha256=sha256(root / "artifacts/phase1/split.json"),
        models=dict(encoder=ENCODER, generator=generator),
        candidates=candidates(),
        prompts=prompt_spec(),
        implementation_sha256=implementation_hash(root),
        reference_sha256=references,
        dependency_file_sha256=sha256(root / "requirements-phase4.txt"),
        dependency_lock_sha256=sha256(root / "requirements-phase4.lock.txt"),
        source_review_path=source_review_path,
        source_review_sha256=sha256(root / source_review_path),
        generation=dict(
            max_input_tokens=4096,
            max_new_tokens=512,
            max_attempts=2,
            decoding=generation_spec(
                dict(
                    generator=generator,
                    max_input_tokens=4096,
                    max_new_tokens=512,
                    max_attempts=2,
                )
            ),
        ),
        embeddings=dict(
            pooling="last nonpadding token",
            normalization="L2 per row",
            dtype="float32",
            original_max_length=128,
            representation_max_length=1024,
            instruction=None,
            truncation="fail rather than silently truncate",
        ),
        classifier=dict(
            C=1.0,
            threshold=0.5,
            heads=5,
            solver="liblinear",
            max_iter=1000,
            tol=1e-4,
            normalization="Unit original and representation blocks concatenated with equal weights, no joint normalization",
        ),
        retrieval=dict(
            k_grid=[3, 5, 10],
            fewshot_k=5,
            similarity="exact cosine; descending score, row-ID tie break",
            weights="max(cosine,0), normalize to sum1; zero total -> uniform",
            random="seed42 and stable original query ID, uniform without replacement from sorted fitting IDs",
        ),
        validation="Original 5 grouped multilabel folds over799; fitting-only retrieval and classifier training. Historical201 excluded from CV, not an independent holdout.",
        selection="One maximum-mean-fold-F1 ranking; per-method maxima and global maximum including existing hybrid baseline. Exact ties: baseline first, then registered method/config order. All candidates of a method must finish before its selection/export. No one-SE filtering.",
        uncertainty="1000 group bootstrap resamples within fold; descriptive conditional OOF intervals after selection, no independent significance claim.",
        nested="Optional preregistered restricted kNN procedure: 5 outer existing folds, 4 grouped inner folds, same six kNN choices, earliest registered exact tie. Full nested LLM/architecture selection deferred due generation cost; no unbiased overall selection-procedure estimate.",
        failure_policy="At most2 attempts per explicit invocation, with format-only repair. Resume reattempts failed requests in a new bounded invocation and appends their complete history. Valid completed requests are reused. Persist raw/special-token outputs, token counts, truncation status and errors. Remaining failures keep configurations incomplete; never impute labels, omit rows or export incomplete submissions.",
        export="Freeze each complete method, refit LR on all1000 official labeled rows or retrieve from all1000; unchanged .5 threshold/k/prompts/checkpoints. Test used only after frozen choice. Export a separate valid candidate even below baseline. Preserve previous ZIPs. No uploads.",
        local_policy="Unit/static/synthetic/mock tests only; no full corpus embeddings, generation, CV, test inference or training. GPU work restricted to Kaggle with explicit --full and successful smoke.",
        source_limitations="Literature-inspired adaptations, not reproductions. No annotator histories, given national rules or verified contextual frames. No external downstream datasets. Checkpoint pretraining overlap unknown and not searched. Official scoring-code parity, course template, assistance policy and independent external-model rules remain unresolved.",
    )
    write_json(path, manifest)
    write_json(output / "experiment_manifest.json", manifest)
    shutil.copyfile(root / "artifacts/phase3/cv_splits.npz", output / "cv_splits.npz")
    kaggle_name = (
        "phase4-qwen35"
        if generator == GENERATOR
        else "phase4-"
        + re.sub(r"[^a-z0-9-]", "-", generator["model_id"].split("/")[-1].lower())
        + "-"
        + generator["revision"][:8]
    )
    config = dict(
        mode="smoke",
        methods=["retrieval", "cultural_norms", "pragmatics"],
        generator=generator,
        manifest_path=str(manifest_path),
        encoder=ENCODER,
        train_path="/kaggle/input/assignment-3/public_data/train.csv",
        test_path="/kaggle/input/assignment-3/test.csv",
        output_dir=f"/kaggle/working/{kaggle_name}",
        cache_dir=f"/kaggle/working/{kaggle_name}/cache",
        checkpoint_cache="/kaggle/working/hf-cache",
        resume=True,
        generation_batch_size=1,
        embedding_batch_size=8,
        representation_batch_size=2,
        max_input_tokens=4096,
        max_new_tokens=512,
        max_attempts=2,
        bootstrap_resamples=1000,
        nested_knn=True,
    )
    write_json(root / runtime_path, config)
    print(f"Registered {len(candidates())} configurations; no experiments executed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--generator-config", type=Path)
    parser.add_argument("--manifest-path", default="configs/phase4_manifest.json")
    parser.add_argument("--runtime-path", default="configs/phase4_kaggle.json")
    parser.add_argument("--output-path", default="artifacts/phase4/qwen35_update")
    parser.add_argument(
        "--source-review-path",
        default="artifacts/phase4/qwen35_update/source_review.json",
    )
    args = vars(parser.parse_args())
    register(**args)
