"""Fixed Phase 4 study. This module is the only scientific configuration.

Editing a prompt, checkpoint, candidate or decoding limit changes the study.
Use a new output directory afterwards. There is no separate registration step.
"""

from ..models import MODEL_CONFIG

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
    "eos_policy": "tokenizer_and_model",
}
CLASSIFIER = dict(
    MODEL_CONFIG["logistic_regression"],
    threshold=MODEL_CONFIG["threshold"],
    heads=5,
)
METHODS = ("retrieval", "cultural_norms", "pragmatics")
TRAIN_SHA = "183ae70b5600a97dfe2a783bd1287c293e88680e06fefd0632bbf878e0739748"
TEST_SHA = "5f659c69a4adf7cced8c3d3d34cffd36e8df4650d72ac70536241c61454b616f"
K_GRID = (3, 5, 10)
FEWSHOT_K = 5
# Recorded Phase 3 grouped-CV mean for qwen-hybrid-C0.3-a1. A comparison, not a new measurement.
PRIOR_HYBRID_MEAN_F1 = 0.6868862286661702
PRIOR_HYBRID_ID = "qwen-hybrid-C0.3-a1"


def candidates():
    """Fifteen preregistered configurations. Order is the tie-break order."""
    configs = []
    for kind, prefix in (("uniform", "R1-A"), ("weighted", "R1-B")):
        configs.extend(
            dict(id=f"{prefix}-k{k}", method="retrieval", kind=kind, k=k)
            for k in K_GRID
        )
    configs += [
        dict(id="R1-C", method="retrieval", kind="zero", k=0),
        dict(id="R1-D", method="retrieval", kind="random", k=FEWSHOT_K),
        dict(id="R1-E", method="retrieval", kind="retrieved", k=FEWSHOT_K),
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
                    k=FEWSHOT_K,
                )
            )
    return configs


def method_configs(method=None, selected=None):
    rows = candidates()
    if selected is not None:
        wanted = set(selected)
        unknown = wanted - {row["id"] for row in rows}
        if unknown:
            raise ValueError(f"Unknown configuration: {', '.join(sorted(unknown))}")
        rows = [row for row in rows if row["id"] in wanted]
    if method is not None:
        rows = [row for row in rows if row["method"] == method]
    if selected is None and not rows:
        raise ValueError("No configurations selected")
    return rows
