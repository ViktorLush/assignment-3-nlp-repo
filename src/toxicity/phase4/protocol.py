"""Small, fixed candidate registry; no result-dependent expansion."""

from pathlib import Path

from ..data import CULTURES, sha256
from ..utils import fingerprint, read_json

ENCODER = {
    "model_id": "Qwen/Qwen3-Embedding-0.6B",
    "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "license": "apache-2.0",
}
GENERATOR = {
    "model_id": "Qwen/Qwen3.5-4B",
    "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "license": "apache-2.0",
    "loader": "qwen3_5_text",
    "dtype": "float16",
    "attention": "sdpa",
    "sdpa_backend": "math",
    "enable_thinking": False,
}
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


def candidates():
    configs = []
    for kind, prefix in (("uniform", "R1-A"), ("weighted", "R1-B")):
        configs.extend(
            dict(id=f"{prefix}-k{k}", method="retrieval", kind=kind, k=k)
            for k in (3, 5, 10)
        )
    configs += [
        dict(id="R1-C", method="retrieval", kind="zero", k=0),
        dict(id="R1-D", method="retrieval", kind="random", k=5),
        dict(id="R1-E", method="retrieval", kind="retrieved", k=5),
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
                    C=1.0,
                    k=5,
                )
            )
    return configs


def implementation_hash(root):
    root = Path(root)
    paths = sorted((root / "src/toxicity/phase4").glob("*.py"))
    paths += [
        root / "src/toxicity" / f"{name}.py"
        for name in (
            "data",
            "metrics",
            "export",
            "models",
            "linear",
            "embeddings",
            "runtime",
            "utils",
            "phase2_core",
        )
    ]
    return fingerprint({str(p.relative_to(root)): sha256(p) for p in paths})


def registered_manifest(root, path="configs/phase4_manifest.json"):
    manifest = read_json(Path(root) / path)
    if manifest["cultures"] != list(CULTURES) or manifest["candidates"] != candidates():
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
