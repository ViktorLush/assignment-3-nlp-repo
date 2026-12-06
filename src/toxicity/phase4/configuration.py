"""One editable contract; registrations and runtimes are generated snapshots.

This module intentionally uses only the standard library, including before the
scientific Python environment has been bootstrapped on Kaggle.
"""

import hashlib
import json
import re
from pathlib import Path

CONTRACT_PATH = "configs/phase4.json"
ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def contract(root=ROOT, path=CONTRACT_PATH):
    root = Path(root)
    cfg = read(root / path)
    models = {role: read(root / file) for role, file in cfg["models"].items()}
    for role, model in models.items():
        if not re.fullmatch(r"[0-9a-f]{40}", model.get("revision", "")):
            raise ValueError(f"{role}: exact checkpoint revision required")
        if not model.get("license"):
            raise ValueError(f"{role}: verified license required")
    generator = models["generator"]
    if generator.get("eos_policy") != "tokenizer_and_model":
        raise ValueError("Explicit tokenizer_and_model EOS policy required")
    if generator.get("enable_thinking") is not False or generator.get("loader") not in (
        "qwen3_5_text",
        "auto_causal_lm",
    ):
        raise ValueError("Explicit non-thinking text-only loader required")
    if generator.get("dtype") != "float16":
        raise ValueError("The T4 contract requires FP16 generation")
    if any(type(v) is not int or v < 1 for v in cfg["generation"].values()):
        raise ValueError("Positive integer generation budgets required")
    return cfg, models, read(root / cfg["environment"])


def configuration_files(root=ROOT, path=CONTRACT_PATH):
    cfg, _, environment = contract(root, path)
    return [
        path,
        *cfg["models"].values(),
        cfg["environment"],
        environment["bootstrap_lockfile"],
    ]


def source_fingerprints(root=ROOT):
    root = Path(root)
    paths = sorted((root / "src/toxicity").rglob("*.py"))
    paths += sorted((root / "tests").glob("*.py"))
    paths += [
        root / p
        for p in (
            "scripts/notebooks/build_phase4.py",
            "scripts/research/register_phase4.py",
            "scripts/research/verify_phase4.py",
            "scripts/research/package_phase4.py",
        )
    ]
    return {str(p.relative_to(root)): digest(p) for p in paths}


def runtime_config(root=ROOT, path=CONTRACT_PATH):
    cfg, models, _ = contract(root, path)
    result = dict(cfg["runtime_defaults"], **cfg["generation"], **models)
    result.update(contract_path=path, manifest_path=cfg["manifest_path"])
    result["cache_dir"] = result["output_dir"] + "/cache"
    return result


def runtime_identities(config):
    """Operational edits can resume; numerical/procedural changes need new output.

    Scientific changes are checked against the manifest before this function.
    Input paths may move because their complete bytes are validated separately.
    """
    execution_fields = (
        "generation_batch_size",
        "embedding_batch_size",
        "representation_batch_size",
        "bootstrap_resamples",
        "nested_knn",
    )
    execution = {key: config[key] for key in execution_fields}
    operational = {
        key: value for key, value in config.items() if key not in execution_fields
    }
    return execution, operational


def validate_runtime(config, manifest):
    mismatches = []
    for role in ("generator", "encoder"):
        if config[role] != manifest["models"][role]:
            mismatches.append(role)
    for field in ("max_input_tokens", "max_new_tokens", "max_attempts"):
        if config[field] != manifest["generation"][field]:
            mismatches.append(f"generation setting {field}")
    if mismatches:
        raise ValueError(
            "New scientific registration required: " + ", ".join(mismatches)
        )
    if config["mode"] not in ("smoke", "full"):
        raise ValueError("Unknown execution mode")
    if not config["methods"] or not set(config["methods"]).issubset(
        {c["method"] for c in manifest["candidates"]}
    ):
        raise ValueError("Unknown or empty methods")
    for field in (
        "generation_batch_size",
        "embedding_batch_size",
        "representation_batch_size",
        "bootstrap_resamples",
    ):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"Positive integer required: {field}")
    if type(config["nested_knn"]) is not bool or type(config["resume"]) is not bool:
        raise ValueError("nested_knn and resume must be booleans")


def verify_source(root, manifest_path, *, expected_manifest_sha256=None):
    """Verify before importing ML libraries or downloading checkpoint weights."""
    root = Path(root)
    path = root / manifest_path
    if expected_manifest_sha256 and digest(path) != expected_manifest_sha256:
        raise ValueError(
            "Notebook/source manifest fingerprint mismatch; rebuild the notebook"
        )
    manifest = read(path)
    expected = dict(manifest["source_sha256"], **manifest["configuration_sha256"])
    expected.update(
        {
            "requirements-phase4.txt": manifest["dependency_file_sha256"],
            "requirements-phase4.lock.txt": manifest["dependency_lock_sha256"],
            manifest["source_review_path"]: manifest["source_review_sha256"],
            "artifacts/phase3/cv_splits.npz": manifest["split_sha256"],
            "artifacts/phase1/split.json": manifest["group_sha256"],
            **manifest["reference_sha256"],
        }
    )
    mismatches = [
        p
        for p, sha in expected.items()
        if not (root / p).is_file() or digest(root / p) != sha
    ]
    if mismatches:
        raise ValueError(
            "Source/configuration fingerprint mismatch: " + ", ".join(mismatches)
        )
    if source_fingerprints(root) != manifest["source_sha256"]:
        raise ValueError(
            "Source file inventory changed; new scientific registration required"
        )
    return manifest
