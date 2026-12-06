"""Freeze Phase 4 before any full experiment. No downloads or model execution."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from toxicity.data import CULTURES, sha256
from toxicity.phase4.configuration import (
    CONTRACT_PATH,
    configuration_files,
    contract,
    digest,
    runtime_config,
    source_fingerprints,
    verify_source,
)
from toxicity.phase4.generation import atomic_json, generation_spec
from toxicity.phase4.prompts import prompt_spec
from toxicity.phase4.protocol import (
    CLASSIFIER,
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
    contract_path=CONTRACT_PATH,
    manifest_path=None,
    runtime_path=None,
    output_path=None,
):
    root = Path(root)
    cfg, models, environment = contract(root, contract_path)
    output_path = output_path or cfg.get(
        "evidence_dir", "artifacts/phase4/reliability_audit"
    )
    manifest_path = manifest_path or cfg["manifest_path"]
    runtime_path = runtime_path or cfg["runtime_path"]
    path, runtime_file = root / manifest_path, root / runtime_path
    if path.exists() and not runtime_file.exists():
        existing = verify_source(root, str(manifest_path))
        if existing["contract_path"] != contract_path:
            raise ValueError("Partial registration belongs to another contract")
        config = runtime_config(root, contract_path)
        config["manifest_path"] = str(manifest_path)
        output = root / output_path
        record = output / "experiment_manifest.json"
        if record.exists() and read_json(record) != existing:
            raise ValueError("Registration output belongs to another study")
        split = output / "cv_splits.npz"
        if split.exists() and sha256(split) != existing["split_sha256"]:
            raise ValueError("Partial registration CV copy changed")
        atomic_json(runtime_file, config)
        if not record.exists():
            atomic_json(record, existing)
        if not split.exists():
            shutil.copyfile(root / "artifacts/phase3/cv_splits.npz", split)
        print("Recovered missing runtime snapshot; immutable manifest unchanged.")
        return existing
    if path.exists() or runtime_file.exists():
        raise ValueError(
            "Registration snapshots already exist; preserve them and register a new contract/path. Never overwrite historical registrations."
        )
    output = root / output_path
    if any(
        (output / name).exists()
        for name in ("gpu_smoke.json", "run_context.json", "experiment_manifest.json")
    ):
        raise ValueError(
            "Registration output already initialized; choose a fresh registration directory"
        )
    generator = models["generator"]
    source_review_path = cfg["source_review_path"]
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
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ).strip()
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
        contract_path=contract_path,
        configuration_sha256={
            p: digest(root / p) for p in configuration_files(root, contract_path)
        },
        source_sha256=source_fingerprints(root),
        source_provenance=dict(
            base_git_revision=source_revision,
            worktree_modified=dirty,
            identity="Complete source_sha256 snapshot; this is not a claim that uncommitted changes exist at base_git_revision. Actual fetched commit/archive is recorded by each execution.",
        ),
        environment=environment,
        models=models,
        candidates=candidates(cfg),
        prompts=prompt_spec(),
        implementation_sha256=implementation_hash(root),
        reference_sha256=references,
        dependency_file_sha256=sha256(root / "requirements-phase4.txt"),
        dependency_lock_sha256=sha256(root / "requirements-phase4.lock.txt"),
        source_review_path=source_review_path,
        source_review_sha256=sha256(root / source_review_path),
        generation=dict(
            **cfg["generation"],
            decoding=generation_spec(
                dict(
                    generator=generator,
                    **cfg["generation"],
                )
            ),
        ),
        embeddings=cfg["embeddings"],
        classifier=dict(
            **CLASSIFIER,
            normalization="Unit original and representation blocks concatenated with equal weights, no joint normalization",
        ),
        retrieval=cfg["retrieval"],
        validation="Original 5 grouped multilabel folds over799; fitting-only retrieval and classifier training. Historical201 excluded from CV, not an independent holdout.",
        selection="One maximum-mean-fold-F1 ranking; per-method maxima and global maximum including existing hybrid baseline. Exact ties: baseline first, then registered method/config order. All candidates of a method must finish before its selection/export. No one-SE filtering.",
        uncertainty="1000 group bootstrap resamples within fold; descriptive conditional OOF intervals after selection, no independent significance claim.",
        nested="Optional preregistered restricted kNN procedure: 5 outer existing folds, 4 grouped inner folds, same six kNN choices, earliest registered exact tie. Full nested LLM/architecture selection deferred due generation cost; no unbiased overall selection-procedure estimate.",
        failure_policy="At most2 attempts per explicit invocation, with format-only repair. Resume reattempts failed requests in a new bounded invocation and appends their complete history. Valid completed requests are reused. Persist raw/special-token outputs, token counts, truncation status and errors. Remaining failures keep configurations incomplete; never impute labels, omit rows or export incomplete submissions.",
        export="Freeze each complete method, refit LR on all1000 official labeled rows or retrieve from all1000; unchanged .5 threshold/k/prompts/checkpoints. Test used only after frozen choice. Export a separate valid candidate even below baseline. Preserve previous ZIPs. No uploads.",
        local_policy="Unit/static/synthetic/mock tests only; no full corpus embeddings, generation, CV, test inference or training. GPU work restricted to Kaggle with explicit --full and successful smoke.",
        source_limitations="Literature-inspired adaptations, not reproductions. No annotator histories, given national rules or verified contextual frames. No external downstream datasets. Checkpoint pretraining overlap unknown and not searched. Official scoring-code parity, course template, assistance policy and independent external-model rules remain unresolved.",
    )
    config = runtime_config(root, contract_path)
    config["manifest_path"] = str(manifest_path)
    atomic_json(path, manifest)
    atomic_json(runtime_file, config)
    write_json(output / "experiment_manifest.json", manifest)
    shutil.copyfile(root / "artifacts/phase3/cv_splits.npz", output / "cv_splits.npz")
    print(
        f"Registered {len(candidates())} configurations at {manifest_path}; no experiments executed."
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-path", default=CONTRACT_PATH)
    parser.add_argument("--manifest-path")
    parser.add_argument("--runtime-path")
    parser.add_argument("--output-path")
    register(**vars(parser.parse_args()))
