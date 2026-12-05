"""Verify historical numeric claims from saved predictions, without test tuning."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from toxicity.data import sha256
from toxicity.metrics import evaluate
from toxicity.phase2_core import diagnostics
from toxicity.phase3_core import Study, read_json
from toxicity.utils import write_json

s = Study()
out = s.output
refs = [
    "lexical-wc-original-C1-a1",
    "semantic-wc-original-C0.3-a1",
    "hybrid-w-original-C0.1-a1",
]
review = {}
for identifier in refs:
    r = read_json(s.root / f"artifacts/phase2/configurations/{identifier}.json")
    with np.load(s.root / f"artifacts/phase2/predictions/{identifier}.npz") as z:
        for key, expected in [
            ("row_ids", s.ids),
            ("fold_ids", s.folds),
            ("group_ids", s.groups),
            ("y_true", s.y),
        ]:
            assert np.array_equal(z[key], expected)
        assert evaluate(z["y_true"], z["predictions"]) == r["pooled_oof"]
        d = diagnostics(s.texts, s.y, z["probabilities"])
    review[identifier] = {
        "mean_cv_f1": r["mean_cv_f1"],
        "pooled_oof_f1": r["pooled_oof"]["macro_f1"],
        "unanimous": d["slices"]["unanimous"]["official"]["macro_f1"],
        "disputed": d["slices"]["disputed"]["official"]["macro_f1"],
    }
    # Frozen references copied into Phase3 so downstream comparisons do not rewrite history.
    write_json(out / f"references/{identifier}.json", r)
with np.load(s.root / "artifacts/phase1/validation_predictions.npz") as z:
    review["phase1_holdout"] = evaluate(z["y_true"], z["y_pred"])
for identifier in [
    "lexical-wc-original-C0.3-a1",
    "hybrid-w-original-C1-a1",
    "lexical-w-original-C0.3-a1",
]:
    r = read_json(s.root / f"artifacts/phase2/configurations/{identifier}.json")
    review[identifier] = {"mean_cv_f1": r["mean_cv_f1"]}
review["owner_reported_codabench"] = {
    "macro_f1": 0.658505219039076,
    "status": "owner report only; no evaluated submission ID/link verified; excluded from selection",
}
review["Grok_full_review"] = (
    "No separate review file found; current pasted claims are motivation, not verified semantic annotations."
)
review["sources"] = {
    str(p.relative_to(s.root)): sha256(p)
    for p in list((s.root / "info").glob("*.pdf"))
    + [
        s.root / "AGENTS.md",
        s.root / "README.md",
        s.root / "data/public_data/README.md",
    ]
}
comp = read_json(out / "sources/competition_public_metadata.json")
review["competition_retrieval"] = {
    "source": "https://www.codabench.org/api/competitions/18753/",
    "bytes": (out / "sources/competition_public_metadata.json").stat().st_size,
    "make_programs_available": comp.get("make_programs_available"),
    "warning": "No organizer-only files or leaderboard responses downloaded; public page metadata only.",
}
review["template"] = (
    "Retrieved Colab page remains a sign-in shell; official notebook contents not obtained."
)
review["checkpoint_provenance"] = {
    "qwen": "Official model card: multilingual Qwen3 embedding model, contrastive/multistage training. Full training examples not enumerated; exact overlap unknown. Apache-2.0. No external downstream data downloaded.",
    "deberta": "Official card: 12-layer hidden768 encoder pretrained on160GB as DeBERTaV2; 128K vocabulary. MIT. Broad corpus overlap with assignment unknown. Pretraining LM/mask heads discarded; pooler/classifier newly initialized.",
}
write_json(out / "sources/source_review.json", review)
print(json.dumps(review, indent=2))
