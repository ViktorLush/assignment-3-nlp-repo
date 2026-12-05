"""Restricted nested diagnostic: the same 20 registered frozen/hybrid choices.

This never enters global model selection and does not estimate neural selection.
The supplement is registered after main frozen CV was seen, before nested fits.
"""

import time
from datetime import datetime, timezone

import numpy as np

from .data import sha256
from .metrics import evaluate
from .phase2_core import diagnostics, grouped_folds, paired_comparison
from .phase3_core import fit_linear, read_json
from .phase3_encoders import embed
from .phase3_final import ORIGINAL, load_probs
from .utils import write_json


def register(study):
    path = study.output / "nested_frozen_protocol.json"
    if path.exists():
        return read_json(path)
    protocol = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "timing": "Supplement registered after ordinary Qwen CV scores were observed, before executing any nested diagnostic fits. Not an untouched confirmatory experiment.",
        "scope": "Only the same 20 already-registered frozen/hybrid configurations; no new model, threshold, C, or feature choices. Excluded from global ranking and export decisions.",
        "outer": "Identical five registered grouped folds on799rows",
        "inner": "Four grouped multilabel folds inside each outer fitting partition; same seed42",
        "selection": "Highest mean inner-fold official F1; exact ties semantic before hybrid, then smaller C, then alpha nearest1. Applied once per outer fit.",
        "candidates": [
            {"kind": kind, "C": c, "alpha": a}
            for kind, alphas in [("semantic", [1.0]), ("hybrid", [0.5, 1.0, 2.0])]
            for a in alphas
            for c in study.manifest["C_grid"]
        ],
        "interpretation": "Nested evaluation of restricted frozen-family selection only; full Phase3 architecture-selection procedure is not nested. Earlier hypotheses and checkpoints were informed by reused data.",
    }
    write_json(path, protocol)
    study.log("restricted_nested_diagnostic_registered")
    return protocol


def run(study):
    study.prior("09")  # Both frozen representation studies are already complete.
    protocol = register(study)
    path = study.output / "nested_frozen/result.json"
    if path.exists():
        result = read_json(path)
        prediction_path = study.output / "nested_frozen/predictions.npz"
        if sha256(prediction_path) != result["predictions_sha256"]:
            raise ValueError("Nested prediction cache changed")
        with np.load(prediction_path) as z:
            for key, expected in [
                ("row_ids", study.ids),
                ("group_ids", study.groups),
                ("fold_ids", study.folds),
                ("y_true", study.y),
            ]:
                if not np.array_equal(z[key], expected):
                    raise ValueError("Nested alignment changed")
        return result
    embeddings = embed(study, study.texts, study.ids, "fit799")
    start = time.perf_counter()
    oof = np.full(study.y.shape, np.nan)
    records = []
    for outer in range(5):
        fit, val = (
            np.flatnonzero(study.folds != outer),
            np.flatnonzero(study.folds == outer),
        )
        inner = grouped_folds(study.y[fit], study.groups[fit], 4)
        if set(study.groups[fit]) & set(study.groups[val]):
            raise ValueError("Outer group leakage")
        write_json(
            study.output / f"nested_frozen/splits-{outer}.json",
            {
                "outer_fit": study.ids[fit].tolist(),
                "outer_validation": study.ids[val].tolist(),
                "inner_fold_ids": inner.tolist(),
                "unit": "original near-duplicate group",
            },
        )
        candidates = []
        for cfg in protocol["candidates"]:
            scores = []
            for fold in range(4):
                f, v = fit[inner != fold], fit[inner == fold]
                _, pv, _ = fit_linear(
                    cfg["kind"],
                    cfg["C"],
                    cfg["alpha"],
                    study.texts[f],
                    study.y[f],
                    study.texts[v],
                    embeddings[f],
                    embeddings[v],
                )
                scores.append(evaluate(study.y[v], (pv >= 0.5).astype(int))["macro_f1"])
            candidates.append(
                {
                    "config": cfg,
                    "inner_fold_f1": scores,
                    "mean_inner_f1": float(np.mean(scores)),
                }
            )
        selected = min(
            candidates,
            key=lambda r: (
                -r["mean_inner_f1"],
                r["config"]["kind"] == "hybrid",
                r["config"]["C"],
                abs(np.log(r["config"]["alpha"])),
                r["config"]["alpha"],
            ),
        )
        cfg = selected["config"]
        pt, pv, meta = fit_linear(
            cfg["kind"],
            cfg["C"],
            cfg["alpha"],
            study.texts[fit],
            study.y[fit],
            study.texts[val],
            embeddings[fit],
            embeddings[val],
        )
        oof[val] = pv
        record = {
            "outer_fold": outer,
            "selected": cfg,
            "candidates": candidates,
            "train": evaluate(study.y[fit], (pt >= 0.5).astype(int)),
            "outer_evaluation": evaluate(study.y[val], (pv >= 0.5).astype(int)),
            **meta,
        }
        records.append(record)
        write_json(study.output / f"nested_frozen/fold-{outer}.json", record)
        print(
            "Restricted nested outer fold",
            outer,
            record["outer_evaluation"]["macro_f1"],
            cfg,
            flush=True,
        )
    predicted = (oof >= 0.5).astype(int)
    np.savez_compressed(
        study.output / "nested_frozen/predictions.npz",
        row_ids=study.ids,
        fold_ids=study.folds,
        group_ids=study.groups,
        y_true=study.y,
        probabilities=oof,
        predictions=predicted,
        config_id=np.array("nested-frozen-family-selection-procedure"),
    )
    result = {
        "status": "fully_evaluated",
        "protocol": protocol,
        "folds": records,
        "mean_outer_f1": float(
            np.mean([r["outer_evaluation"]["macro_f1"] for r in records])
        ),
        "std_outer_f1": float(
            np.std([r["outer_evaluation"]["macro_f1"] for r in records], ddof=1)
        ),
        "pooled_oof": evaluate(study.y, predicted),
        "diagnostics": diagnostics(study.texts, study.y, oof),
        "runtime_seconds": time.perf_counter() - start,
        "predictions_sha256": sha256(study.output / "nested_frozen/predictions.npz"),
        "paired_vs_original": paired_comparison(
            study.y,
            (load_probs(study, ORIGINAL) >= 0.5).astype(int),
            predicted,
            study.groups,
            study.folds,
            1000,
        ),
        "role": "Restricted procedure evaluation, with data-reuse limitations; excluded from global choice/export rule",
    }
    write_json(path, result)
    return result
