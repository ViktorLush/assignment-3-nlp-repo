"""Freeze using inner CV, paired diagnostics, then one final holdout batch/export."""

import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from .data import CULTURES, load_test, load_train, sha256
from .export import export_submission, validate_submission
from .metrics import evaluate
from .phase2_core import (
    diagnostics,
    feature_matrices,
    new_heads,
    paired_comparison,
    probabilities,
    select_one_se,
)
from .phase2_embeddings import embed_texts
from .utils import utc_now, write_json


def paired_diagnostics(study, identifiers):
    base_id = study.prior("00")["selected"]
    with np.load(study.output / "predictions" / f"{base_id}.npz") as z:
        base = z["predictions"].copy()
        base_probs = z["probabilities"].copy()
    folder = study.output / "paired_diagnostics"
    folder.mkdir(exist_ok=True)
    for identifier in dict.fromkeys(identifiers):
        path = folder / f"{identifier}.json"
        if path.exists():
            continue
        with np.load(study.output / "predictions" / f"{identifier}.npz") as z:
            predicted = z["predictions"].copy()
            probs = z["probabilities"].copy()
        compared = paired_comparison(
            study.y, base, predicted, study.groups, study.folds
        )
        write_json(path, {"baseline": base_id, "candidate": identifier, **compared})
        examples = []
        for i, culture in enumerate(CULTURES):
            base_ok, new_ok = (
                base[:, i] == study.y[:, i],
                predicted[:, i] == study.y[:, i],
            )
            masks = {
                "both_correct": base_ok & new_ok,
                "baseline_wrong_candidate_correct": ~base_ok & new_ok,
                "baseline_correct_candidate_wrong": base_ok & ~new_ok,
                "both_wrong": ~base_ok & ~new_ok,
            }
            for name, mask in masks.items():
                for j in np.flatnonzero(mask)[:3]:
                    examples.append(
                        {
                            "row_id": int(study.ids[j]),
                            "text_sha256": hashlib.sha256(
                                study.texts[j].encode()
                            ).hexdigest(),
                            "fold": int(study.folds[j]),
                            "culture": culture,
                            "transition": name,
                            "truth": int(study.y[j, i]),
                            "baseline_prediction": int(base[j, i]),
                            "candidate_prediction": int(predicted[j, i]),
                            "baseline_probability": float(base_probs[j, i]),
                            "candidate_probability": float(probs[j, i]),
                            "Input Data": study.texts[j],
                        }
                    )
        pd.DataFrame(examples).to_csv(
            folder / f"{identifier}_examples.csv", index=False
        )
        print(f"Paired OOF diagnostics saved: {identifier}", flush=True)


def finalize(study, test_path):
    output = study.output
    completed = output / "final_evaluation.json"
    if completed.exists():
        result = json.loads(completed.read_text())
        if result["status"] == "completed":
            study.verify_preservation()
            print(
                "Final holdout batch already completed; preserving it without another holdout evaluation",
                flush=True,
            )
            return result
    original = study.result(study.prior("00")["selected"])
    lexical = study.result(study.prior("04")["selected"])
    semantic = study.result(study.prior("06")["selected"])
    hybrid_stage = study.prior("07")
    hybrid = study.result(hybrid_stage["selected"])
    finalists = [lexical, semantic, hybrid]
    chosen, rule = select_one_se(finalists)
    selection = {
        "selected_config": chosen["config_id"],
        "config": chosen["config"],
        "selection": rule,
        "finalists": [r["config_id"] for r in finalists],
        "selected_before_holdout_at_utc": utc_now(),
        "criterion": study.manifest["selection_rule"],
        "cv_mean": chosen["mean_cv_f1"],
        "original_cv_mean": original["mean_cv_f1"],
        "holdout_role": "Previously inspected diagnostic holdout; no reselection allowed",
        "test_role": "Frozen selected-method inference only; owner-reported leaderboard result excluded from selection",
    }
    selection_path = output / "model_selection.json"
    if selection_path.exists():
        old = json.loads(selection_path.read_text())
        if (
            old["selected_config"] != selection["selected_config"]
            or old["config"] != selection["config"]
        ):
            raise ValueError(
                "Final selection was already frozen with a different configuration"
            )
        selection = old
    else:
        write_json(selection_path, selection)
        study.log("final_selection_frozen", **selection)
    # Predeclared main candidates; include negative tokenizer and lexical controls.
    main_ids = [
        original["config_id"],
        study.prior("01")["selected"],
        lexical["config_id"],
        study.prior("03")["primary_alternative"],
        study.prior("05")["selected"],
        semantic["config_id"],
        hybrid_stage["fixed_weight_configuration"],
        hybrid["config_id"],
        "lexical-w-original-C1-a1",
        "lexical-c-original-C1-a1",
    ]
    paired_diagnostics(study, main_ids)

    frame, y = load_train(study.train_path)
    texts = frame["Input Data"].to_numpy()
    val = np.asarray(study.split["validation_indices"], dtype=int)
    study.load_fitting_embeddings()
    holdout_start = utc_now()
    study.log(
        "final_holdout_batch_started",
        selection_file_sha256=sha256(selection_path),
        at=holdout_start,
    )
    val_embeddings = embed_texts(output, texts[val], val, "holdout201")
    rows = []
    holdout_dir = output / "holdout"
    holdout_dir.mkdir(exist_ok=True)
    for result in {r["config_id"]: r for r in [original, *finalists]}.values():
        identifier, cfg = result["config_id"], result["config"]
        cache = holdout_dir / f"{identifier}.json"
        if cache.exists():
            rows.append(json.loads(cache.read_text()))
            continue
        tick = time.perf_counter()
        xf, xv, counts = feature_matrices(
            cfg, study.texts, texts[val], study.embeddings, val_embeddings
        )
        heads = new_heads(cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            heads.fit(xf, study.y)
        fit_seconds = time.perf_counter() - tick
        train_prob = probabilities(heads, xf)
        tick = time.perf_counter()
        val_prob = probabilities(heads, xv)
        inference_seconds = time.perf_counter() - tick
        entry = {
            "config_id": identifier,
            "config": cfg,
            "selected_by_inner_cv": identifier == chosen["config_id"],
            "in_sample_fitting_799": evaluate(study.y, (train_prob >= 0.5).astype(int)),
            "holdout_201": evaluate(y[val], (val_prob >= 0.5).astype(int)),
            "holdout_diagnostics": diagnostics(texts[val], y[val], val_prob),
            "feature_counts": counts,
            "fit_seconds": fit_seconds,
            "holdout_inference_seconds": inference_seconds,
        }
        np.savez_compressed(
            holdout_dir / f"{identifier}.npz",
            row_ids=val,
            y_true=y[val],
            probabilities=val_prob,
            predictions=(val_prob >= 0.5).astype(int),
            config_id=np.array(identifier),
        )
        write_json(cache, entry)
        rows.append(entry)
        print(
            f"Final holdout {identifier}: {entry['holdout_201']['macro_f1']:.6f} (selection unchanged)",
            flush=True,
        )

    pd.DataFrame(
        [
            {
                "config_id": r["config_id"],
                "selected_by_inner_cv": r["selected_by_inner_cv"],
                "in_sample_f1": r["in_sample_fitting_799"]["macro_f1"],
                "holdout_f1": r["holdout_201"]["macro_f1"],
                **r["holdout_201"]["per_culture"],
            }
            for r in rows
        ]
    ).to_csv(output / "holdout_results.csv", index=False)
    if json.loads(selection_path.read_text()) != selection:
        raise ValueError("Selection changed after holdout access")

    improved = (
        chosen["config_id"] != original["config_id"]
        and chosen["mean_cv_f1"] > original["mean_cv_f1"]
    )
    export = {
        "status": "not_generated",
        "reason": "Retained configuration does not improve the original inner-CV mean",
    }
    if improved:
        test = load_test(test_path)
        raw_test = tuple(test["Input Data"])
        before = sha256(test_path)
        cfg = chosen["config"]
        full_embeddings, test_embeddings = None, None
        if cfg["kind"] != "lexical":
            full_embeddings = np.empty(
                (len(texts), study.embeddings.shape[1]), dtype=np.float32
            )
            full_embeddings[study.ids] = study.embeddings
            full_embeddings[val] = val_embeddings
            test_embeddings = embed_texts(
                output, raw_test, np.arange(len(raw_test)), "test1000"
            )
        xf, xt, counts = feature_matrices(
            cfg, texts, raw_test, full_embeddings, test_embeddings
        )
        heads = new_heads(cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            heads.fit(xf, y)
        test_probs = probabilities(heads, xt)
        predicted = (test_probs >= 0.5).astype(int)
        candidate = output / "candidate_submission.zip"
        export = {
            "status": "generated",
            "config_id": chosen["config_id"],
            "path": str(candidate),
            "validation": export_submission(candidate, raw_test, predicted),
            "feature_counts_full_train": counts,
            "test_sha256": before,
            "score_claim": "Provisional CV-selected candidate only; no competition test score or upload",
        }
        if sha256(test_path) != before:
            raise ValueError("Test source changed during inference")
        export["independent_reopen"] = validate_submission(
            candidate, load_test(test_path)["Input Data"]
        )
        write_json(output / "candidate_export.json", export)
    result = {
        "status": "completed",
        "selection": selection,
        "holdout_batch_started_at_utc": holdout_start,
        "holdout_batch_finished_at_utc": utc_now(),
        "holdout_results": rows,
        "export": export,
        "no_reselection_after_holdout": True,
        "phase1_preserved": True,
        "owner_reported_phase1_codabench_f1": 0.658505219039076,
        "competition_evidence": "Owner report only; no submission ID/link/screenshot verified. No Phase 2 candidate upload.",
    }
    study.verify_preservation()
    write_json(completed, result)
    study.log(
        "final_evaluation_completed",
        selected=chosen["config_id"],
        export_status=export["status"],
    )
    return result
