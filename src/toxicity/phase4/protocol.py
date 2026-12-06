"""Small, fixed candidate registry; no result-dependent expansion."""

from pathlib import Path

from ..data import CULTURES, sha256
from ..models import MODEL_CONFIG
from ..utils import fingerprint
from .configuration import contract, source_fingerprints, verify_source

_CONFIG, _MODELS, _ENVIRONMENT = contract()
ENCODER, GENERATOR = _MODELS["encoder"], _MODELS["generator"]
CLASSIFIER = dict(
    MODEL_CONFIG["logistic_regression"],
    threshold=MODEL_CONFIG["threshold"],
    heads=len(CULTURES),
)
METHODS = ("retrieval", "cultural_norms", "pragmatics")
TRAIN_SHA = "183ae70b5600a97dfe2a783bd1287c293e88680e06fefd0632bbf878e0739748"
TEST_SHA = "5f659c69a4adf7cced8c3d3d34cffd36e8df4650d72ac70536241c61454b616f"
SPLIT_SHA = "91031f3b8d5f30bdcde5fbcdffe7d8cd7e2b5781b0f442a830f1bbdb16b1f589"
REFERENCES = {
    "tfidf": ("phase2", "lexical-wc-original-C1-a1"),
    "tfidf_regularized": ("phase2", "lexical-wc-original-C0.3-a1"),
    "minilm": ("phase2", "semantic-wc-original-C1-a1"),
    "minilm_hybrid": ("phase2", "hybrid-w-original-C1-a1"),
    "qwen": ("phase3", "qwen-semantic-C1-a1"),
    "qwen_hybrid": ("phase3", "qwen-hybrid-C0.3-a1"),
    "deberta_frozen": ("phase3", "deberta-frozen-five-seed42"),
    "deberta_last2": ("phase3", "deberta-last2-five-seed42"),
    "deberta_full": ("phase3", "deberta-full-five-seed42"),
}


def candidates(config=None):
    config = _CONFIG if config is None else config
    configs = []
    for kind, prefix in (("uniform", "R1-A"), ("weighted", "R1-B")):
        configs.extend(
            dict(id=f"{prefix}-k{k}", method="retrieval", kind=kind, k=k)
            for k in config["retrieval"]["k_grid"]
        )
    configs += [
        dict(id="R1-C", method="retrieval", kind="zero", k=0),
        dict(
            id="R1-D",
            method="retrieval",
            kind="random",
            k=config["retrieval"]["fewshot_k"],
        ),
        dict(
            id="R1-E",
            method="retrieval",
            kind="retrieved",
            k=config["retrieval"]["fewshot_k"],
        ),
    ]
    for method, prefix, representation in (
        ("cultural_norms", "R2", "norms"),
        ("pragmatics", "R3", "frames"),
    ):
        for suffix, kind in (
            ("A", "representation"),
            ("B", "combined"),
            ("C", "reasoned"),
        ):
            configs.append(
                dict(
                    id=f"{prefix}-{suffix}",
                    method=method,
                    kind=kind,
                    representation=representation,
                    C=CLASSIFIER["C"],
                    k=config["retrieval"]["fewshot_k"],
                )
            )
    return configs


def implementation_hash(root):
    return fingerprint(source_fingerprints(root))


def registered_manifest(root, path=None):
    if path is None:
        path = contract(root)[0]["manifest_path"]
    manifest = verify_source(root, path)
    cfg, models, _ = contract(root, manifest["contract_path"])
    if models != manifest["models"] or any(
        cfg["generation"][k] != manifest["generation"][k] for k in cfg["generation"]
    ):
        raise ValueError("Scientific contract differs from registration")
    if manifest["cultures"] != list(CULTURES) or manifest["candidates"] != candidates(
        cfg
    ):
        raise ValueError("Candidate registry differs from preregistration")
    if manifest["implementation_sha256"] != implementation_hash(root):
        raise ValueError(
            "Phase 4 source changed: explicitly register a new study before running"
        )
    if (
        sha256(Path(root) / "requirements-phase4.txt")
        != manifest["dependency_file_sha256"]
    ):
        raise ValueError("Registered dependencies changed")
    if (
        sha256(Path(root) / "requirements-phase4.lock.txt")
        != manifest["dependency_lock_sha256"]
    ):
        raise ValueError("Registered dependency lock changed")
    if (
        sha256(
            Path(root)
            / manifest.get("source_review_path", "artifacts/phase4/source_review.json")
        )
        != manifest["source_review_sha256"]
    ):
        raise ValueError("Registered scientific source review changed")
    return manifest
