"""Frozen-parent ensemble, one global selection, historical diagnostics and export."""

import time
from datetime import datetime, timezone

import numpy as np

from .data import load_test, sha256
from .export import export_submission, validate_submission
from .metrics import evaluate
from .models import make_model
from .phase2_core import paired_comparison, probabilities
from .phase3_core import fit_linear, read_json
from .utils import write_json

ORIGINAL = "lexical-wc-original-C1-a1"


def prediction_path(study, identifier):
    own = study.output / f"predictions/{identifier}.npz"
    return (
        own
        if own.exists()
        else study.root / f"artifacts/phase2/predictions/{identifier}.npz"
    )


def load_probs(study, identifier):
    with np.load(prediction_path(study, identifier)) as z:
        if not (
            np.array_equal(z["row_ids"], study.ids)
            and np.array_equal(z["fold_ids"], study.folds)
        ):
            raise ValueError("OOF pairing mismatch")
        return z["probabilities"].copy()


def completed(study):
    paths = list((study.output / "configurations").glob("*.json")) + list(
        (study.output / "references").glob("*.json")
    )
    return [
        read_json(p)
        for p in paths
        if read_json(p).get("status") in ("fully_evaluated", "completed")
    ]


def rank_key(result):
    cfg = result["config"]
    kind = cfg["kind"]
    order = (
        0
        if result["config_id"] == ORIGINAL
        else (
            1
            if kind == "semantic"
            else 2
            if kind == "hybrid"
            else 7
            if kind == "ensemble"
            else {
                "frozen": 3,
                "last2": 4,
                "full": 6 if cfg.get("conditioned") else 5,
            }.get(cfg.get("adaptation"), 8)
        )
    )
    return (-result["mean_cv_f1"], order, result["config_id"])


def select_global(results):
    eligible = [r for r in results if r["config"].get("seed", 42) == 42]
    if not eligible:
        raise ValueError("No eligible results")
    return min(eligible, key=rank_key)


def export_eligible(delta, fold_deltas, interval):
    return bool(
        delta >= 0.005
        and np.count_nonzero(np.array(fold_deltas) > 0) >= 4
        and interval[0] > 0
    )


def ensemble(study):
    study.prior("11")
    repeat_path = study.output / "seed_repeats.json"
    if not repeat_path.exists():
        neural = [
            r
            for r in completed(study)
            if r["config"]["kind"] == "neural" and r["config"]["seed"] == 42
        ]
        winner = max(neural, key=lambda r: r["mean_cv_f1"])
        projected = 2 * winner["runtime_seconds"]
        if projected <= 3600:
            from .phase3_neural import evaluate_neural

            repeats = [
                evaluate_neural(
                    study,
                    winner["config"]["adaptation"],
                    winner["config"]["conditioned"],
                    seed,
                )
                for seed in (123, 2026)
            ]
            write_json(
                repeat_path,
                {
                    "status": "fully_evaluated",
                    "parent": winner["config_id"],
                    "configurations": [winner["config_id"]]
                    + [r["config_id"] for r in repeats],
                    "mean_cv_across_seeds": float(
                        np.mean(
                            [winner["mean_cv_f1"]] + [r["mean_cv_f1"] for r in repeats]
                        )
                    ),
                    "limitation": "Only the selected neural architecture is repeated; no best-seed selection or all-architecture seed robustness claim",
                },
            )
        else:
            write_json(
                repeat_path,
                {
                    "status": "not_executed",
                    "projected_extra_seconds": projected,
                    "reason": "Registered 60-minute extra compute gate exceeded",
                    "parent": winner["config_id"],
                },
            )
    results = [
        r
        for r in completed(study)
        if r["config"]["kind"] == "neural"
        and r["config"]["adaptation"] in ("last2", "full")
        and r["config"]["seed"] == 42
    ]
    parent = max(results, key=lambda r: r["mean_cv_f1"])
    identifier = "ensemble-original-" + parent["config_id"]
    cfg = {
        "kind": "ensemble",
        "lexical": ORIGINAL,
        "neural": parent["config_id"],
        "transformer_weight": 0.5,
    }
    cached = study.cached(identifier, cfg)
    if cached:
        study.finish("12", [identifier])
        return
    write_json(
        study.output / "ensemble_parents.json",
        {
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "parents": cfg,
            "rationale": "Highest standalone task-adapted mean CV; equal weight fixed before seeing ensemble score",
        },
    )
    tick = time.perf_counter()
    p = 0.5 * load_probs(study, ORIGINAL) + 0.5 * load_probs(study, parent["config_id"])
    folds = []
    for fold in range(5):
        val = study.folds == fold
        fit = ~val
        # Fitting probabilities are evaluation-mode, after the registered refit.
        with np.load(study.output / f"folds/{parent['config_id']}/{fold}.npz") as z:
            train_p = z["train_probabilities"].copy()
            if not np.array_equal(z["train_row_ids"], study.ids[fit]):
                raise ValueError("Ensemble train pairing mismatch")
        model = make_model().fit(study.texts[fit], study.y[fit])
        lexical = probabilities(
            model.named_steps["classifier"],
            model.named_steps["features"].transform(study.texts[fit]),
        )
        train_p = 0.5 * train_p + 0.5 * lexical
        folds.append(
            {
                "fold": fold,
                "train": evaluate(study.y[fit], (train_p >= 0.5).astype(int)),
                "validation": evaluate(study.y[val], (p[val] >= 0.5).astype(int)),
            }
        )
    study.save_result(
        identifier,
        cfg,
        p,
        folds,
        time.perf_counter() - tick,
        parent_training_seconds=parent["runtime_seconds"],
        cost_note="Ensemble combination timing excludes the two parent fits; adds both inference costs",
    )
    study.finish("12", [identifier])


def final_probabilities(study, result, fit_ids, evaluation_ids, texts, tag):
    """Fixed method, no use of evaluation labels during fitting or inference."""
    cfg = result["config"]
    kind = cfg["kind"]
    if result["config_id"] == ORIGINAL:
        model = make_model().fit(study.all_texts[fit_ids], study.all_y[fit_ids])
        return probabilities(
            model.named_steps["classifier"],
            model.named_steps["features"].transform(texts),
        )
    if kind in ("semantic", "hybrid"):
        from .phase3_encoders import embed

        ef = embed(
            study,
            study.all_texts[fit_ids],
            fit_ids,
            "fit799" if len(fit_ids) == 799 else "all1000",
        )
        ev = embed(study, texts, evaluation_ids, tag)
        started = time.perf_counter()
        pt, pv, meta = fit_linear(
            kind,
            cfg["C"],
            cfg["alpha"],
            study.all_texts[fit_ids],
            study.all_y[fit_ids],
            texts,
            ef,
            ev,
        )
        write_json(
            study.output / f"final_fits/{tag}-{result['config_id']}.json",
            {
                "config": cfg,
                "fit_row_ids": fit_ids.tolist(),
                "evaluation_row_ids": np.asarray(evaluation_ids).tolist(),
                "fit_rows": len(fit_ids),
                "evaluation_rows": len(texts),
                "feature_metadata": meta,
                "train_in_sample": evaluate(
                    study.all_y[fit_ids], (pt >= 0.5).astype(int)
                ),
                "head_fit_and_prediction_seconds": time.perf_counter() - started,
                "threshold": 0.5,
                "selection_frozen": True,
            },
        )
        return pv
    if kind == "neural":
        from .phase3_encoders import release
        from .phase3_neural import infer, tokenize, train_fit

        epochs = max(
            1,
            int(
                np.floor(
                    np.median([f["selected_epoch"] for f in result["folds"]]) + 0.5
                )
            ),
        )
        tokenizer, model, meta, checkpoint = train_fit(
            study,
            result["config_id"],
            tag,
            fit_ids,
            cfg["adaptation"],
            cfg["conditioned"],
            cfg["seed"],
            epochs,
        )
        # Dummy targets give only the required tensor shape; their loss is ignored.
        tokens, targets, stats = tokenize(
            tokenizer,
            texts,
            np.zeros((len(texts), 5), dtype=int),
            cfg["conditioned"],
            study.manifest["neural"]["max_length"],
        )
        probs, _, seconds = infer(model, tokenizer, tokens, targets, cfg["conditioned"])
        write_json(
            study.output / f"final_fits/{tag}-{result['config_id']}.json",
            {
                "fit": meta,
                "inference_seconds": seconds,
                "input_token_statistics": stats,
                "loss_on_dummy_targets": "ignored; never a model-quality result",
            },
        )
        del tokenizer, model
        checkpoint.unlink()
        release()
        return probs
    if kind == "ensemble":
        parent = next(r for r in completed(study) if r["config_id"] == cfg["neural"])
        original = next(r for r in completed(study) if r["config_id"] == ORIGINAL)
        return 0.5 * final_probabilities(
            study, original, fit_ids, evaluation_ids, texts, tag
        ) + 0.5 * final_probabilities(
            study, parent, fit_ids, evaluation_ids, texts, tag
        )
    raise ValueError("Unimplemented final method")


def finalize(study):
    study.prior("12")
    path = study.output / "model_selection.json"
    results = completed(study)
    selected = select_global(results)
    original = next(r for r in results if r["config_id"] == ORIGINAL)
    if path.exists():
        selection = read_json(path)
        if selection["selected_config"] != selected["config_id"]:
            raise ValueError("Frozen final selection mismatch")
    else:
        pairs = paired_comparison(
            study.y,
            (load_probs(study, ORIGINAL) >= 0.5).astype(int),
            (load_probs(study, selected["config_id"]) >= 0.5).astype(int),
            study.groups,
            study.folds,
            1000,
        )
        delta = selected["mean_cv_f1"] - original["mean_cv_f1"]
        allowed = export_eligible(
            delta, pairs["fold_deltas"], pairs["bootstrap"]["percentile_95_interval"]
        )
        selection = {
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "selected_config": selected["config_id"],
            "highest_measured_config": max(results, key=lambda r: r["mean_cv_f1"])[
                "config_id"
            ],
            "mean_cv_f1": selected["mean_cv_f1"],
            "original_mean_cv_f1": original["mean_cv_f1"],
            "delta_mean_cv": delta,
            "rule": study.manifest["selection"],
            "export_rule": study.manifest["export"],
            "export_criterion_met": allowed,
            "paired_comparison": pairs,
            "holdout_role": "Previously inspected historical comparison only; cannot reopen selection",
            "cv_role": "Reused selection folds; no unbiased or confirmatory significance claim",
        }
        write_json(path, selection)
    # Freeze all historical comparison configurations together, before inference.
    batch_path = study.output / "historical_batch.json"
    if batch_path.exists():
        batch = read_json(batch_path)
    else:
        ids = {ORIGINAL, selected["config_id"]}
        for kind in ("semantic", "hybrid"):
            eligible = [
                r
                for r in results
                if r["config"]["kind"] == kind and r["config_id"].startswith("qwen-")
            ]
            ids.add(max(eligible, key=lambda r: r["mean_cv_f1"])["config_id"])
        ids.update(
            r["config_id"]
            for r in results
            if r["config"]["kind"] == "neural" and r["config"]["seed"] == 42
        )
        batch = {
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "configurations": sorted(ids),
        }
        write_json(batch_path, batch)
    split = read_json(study.root / "artifacts/phase1/split.json")
    holdout = np.asarray(split["validation_indices"], dtype=int)
    for identifier in batch["configurations"]:
        report_path = study.output / f"holdout/{identifier}.json"
        if report_path.exists():
            continue
        report_path.parent.mkdir(parents=True, exist_ok=True)
        result = next(r for r in results if r["config_id"] == identifier)
        probs = final_probabilities(
            study, result, study.ids, holdout, study.all_texts[holdout], "holdout201"
        )
        from .phase2_core import diagnostics

        np.savez_compressed(
            study.output / f"holdout/{identifier}.npz",
            row_ids=holdout,
            probabilities=probs,
            y_true=study.all_y[holdout],
        )
        write_json(
            report_path,
            {
                "config_id": identifier,
                "role": "historical inspected holdout; no reselection",
                "diagnostics": diagnostics(
                    study.all_texts[holdout], study.all_y[holdout], probs
                ),
            },
        )
    if selection["export_criterion_met"]:
        verification_path = study.output / "submission_verification.json"
        if not verification_path.exists():
            test = load_test(study.root / "data/test.csv")
            texts = test["Input Data"].to_numpy()
            probs = final_probabilities(
                study,
                selected,
                np.arange(len(study.all_y)),
                np.arange(len(texts)),
                texts,
                "test1000",
            )
            zip_path = study.root / "artifacts/submission_phase3.zip"
            export_submission(zip_path, texts, (probs >= 0.5).astype(int))
            verification = validate_submission(zip_path, texts)
            verification.update(
                {
                    "selected_config": selected["config_id"],
                    "zip_sha256": sha256(zip_path),
                    "test_sha256": sha256(study.root / "data/test.csv"),
                    "fit_rows": len(study.all_y),
                    "upload_status": "not uploaded",
                }
            )
            write_json(verification_path, verification)
            np.savez_compressed(
                study.output / "test_predictions.npz",
                row_ids=np.arange(len(texts)),
                probabilities=probs,
                predictions=(probs >= 0.5).astype(int),
            )
    study.log(
        "final_selection_completed",
        selected=selected["config_id"],
        exported=selection["export_criterion_met"],
    )


def run_final_stage(study, stage):
    if stage == "12":
        return ensemble(study)
    if stage == "final":
        return finalize(study)
    if stage == "report":
        from .phase3_report import build_report

        return build_report(study)
