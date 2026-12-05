"""Phase 3 contracts, fold-local features, and aligned experiment records."""

import time
from pathlib import Path

import numpy as np

from .data import load_train, sha256
from .linear import feature_matrices as feature_matrices
from .linear import fit_linear as fit_linear
from .metrics import evaluate
from .models import check_probabilities as check_probabilities
from .phase2_core import diagnostics, validate_folds
from .utils import fingerprint as fingerprint
from .utils import read_json as read_json
from .utils import write_json


class Study:
    def __init__(self, root=Path("."), output=None):
        self.root = Path(root).resolve()
        self.output = Path(output or self.root / "artifacts/phase3").resolve()
        self.manifest = read_json(self.output / "experiment_manifest.json")
        self.manifest_hash = sha256(self.output / "experiment_manifest.json")
        if (
            sha256(self.root / "data/public_data/train.csv")
            != self.manifest["data_sha256"]
        ):
            raise ValueError("Training fingerprint changed")
        if sha256(self.output / "cv_splits.npz") != self.manifest["split_sha256"]:
            raise ValueError("Registered split changed")
        frame, labels = load_train(self.root / "data/public_data/train.csv")
        self.all_texts = frame["Input Data"].to_numpy()
        self.all_y = labels
        with np.load(self.output / "cv_splits.npz") as z:
            self.ids, self.folds, self.groups = [
                z[k].copy() for k in ("row_ids", "fold_ids", "group_ids")
            ]
            self.y = z["y_true"].copy()
        if not np.array_equal(self.y, labels[self.ids]):
            raise ValueError("OOF label alignment changed")
        self.texts = self.all_texts[self.ids]
        validate_folds(self.y, self.groups, self.folds)

    def log(self, event, **fields):
        from datetime import datetime, timezone

        path = self.output / "execution_log.json"
        records = read_json(path) if path.exists() else []
        records.append(
            {"at_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        )
        write_json(path, records)

    def prior(self, stage):
        record = read_json(self.output / f"stages/EXP-{stage}.json")
        if record["status"] != "fully_evaluated":
            raise ValueError(f"EXP-{stage} is not fully evaluated")
        return record

    def finish(self, stage, identifiers, **fields):
        write_json(
            self.output / f"stages/EXP-{stage}.json",
            {"status": "fully_evaluated", "configurations": identifiers, **fields},
        )
        self.log("stage_completed", stage=stage, configurations=identifiers)

    def cached(self, identifier, config):
        path = self.output / f"configurations/{identifier}.json"
        if not path.exists():
            return None
        result = read_json(path)
        if result.get("status") != "fully_evaluated":
            return None
        if (
            result["config"] != config
            or result["manifest_sha256"] != self.manifest_hash
        ):
            raise ValueError("Cached configuration differs from registration")
        pred_path = self.output / f"predictions/{identifier}.npz"
        if sha256(pred_path) != result["predictions_sha256"]:
            raise ValueError("Prediction artifact fingerprint mismatch")
        with np.load(pred_path) as z:
            for k, expected in [
                ("row_ids", self.ids),
                ("group_ids", self.groups),
                ("fold_ids", self.folds),
                ("y_true", self.y),
            ]:
                if not np.array_equal(z[k], expected):
                    raise ValueError("Cached predictions misaligned")
            check_probabilities(z["probabilities"], len(self.y))
            if not np.array_equal(
                z["predictions"], (z["probabilities"] >= 0.5).astype(int)
            ):
                raise ValueError("Predictions do not match fixed threshold")
            if evaluate(z["y_true"], z["predictions"]) != result["pooled_oof"]:
                raise ValueError("Cached metric disagrees with saved predictions")
            scores = []
            for fold in range(5):
                mask = self.folds == fold
                metric = evaluate(self.y[mask], z["predictions"][mask])
                if metric != result["folds"][fold]["validation"]:
                    raise ValueError("Cached fold metric disagrees with predictions")
                scores.append(metric["macro_f1"])
            if float(np.mean(scores)) != result["mean_cv_f1"]:
                raise ValueError("Cached CV mean disagrees with folds")
        return result

    def save_result(self, identifier, config, oof, fold_records, seconds, **fields):
        check_probabilities(oof, len(self.y))
        path = self.output / f"predictions/{identifier}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        predicted = (oof >= 0.5).astype(int)
        np.savez_compressed(
            path,
            row_ids=self.ids,
            group_ids=self.groups,
            fold_ids=self.folds,
            y_true=self.y,
            probabilities=oof,
            predictions=predicted,
            config_id=np.array(identifier),
        )
        scores = [f["validation"]["macro_f1"] for f in fold_records]
        train = [f["train"]["macro_f1"] for f in fold_records if f.get("train")]
        record = {
            "status": "fully_evaluated",
            "config_id": identifier,
            "config": config,
            "manifest_sha256": self.manifest_hash,
            "mean_cv_f1": float(np.mean(scores)),
            "std_cv_f1": float(np.std(scores, ddof=1)),
            "mean_train_f1": float(np.mean(train)) if train else None,
            "generalization_gap": float(np.mean(train) - np.mean(scores))
            if train
            else None,
            "pooled_oof": evaluate(self.y, predicted),
            "diagnostics": diagnostics(self.texts, self.y, oof),
            "folds": fold_records,
            "runtime_seconds": seconds,
            "predictions_sha256": sha256(path),
            "estimate_role": "reused grouped-CV selection diagnostic, not unbiased procedure estimate",
            **fields,
        }
        record["diagnostics"]["prediction_diversity"] = {
            "fraction_rows_with_culture_disagreement": float(
                (predicted.min(1) != predicted.max(1)).mean()
            ),
            "unique_prediction_vectors": len(np.unique(predicted, axis=0)),
        }
        write_json(self.output / f"configurations/{identifier}.json", record)
        self.log(
            "configuration_completed",
            config_id=identifier,
            mean_cv_f1=record["mean_cv_f1"],
        )
        print(
            f"{identifier}: CV {record['mean_cv_f1']:.6f} SD {record['std_cv_f1']:.6f}",
            flush=True,
        )
        return record

    def verify_preservation(self):
        from .preservation import verify_files

        return verify_files(
            self.root, read_json(self.output / "preservation_hashes.json")
        )


def evaluate_linear(study, embeddings, kind, C, alpha=1.0):
    identifier = f"qwen-{kind}-C{C:g}-a{alpha:g}"
    cfg = {
        "kind": kind,
        "C": C,
        "alpha": alpha,
        "encoder": study.manifest["models"]["qwen"],
    }
    cached = study.cached(identifier, cfg)
    if cached:
        return cached
    start = time.perf_counter()
    oof = np.full(study.y.shape, np.nan)
    records = []
    for fold in range(5):
        fit, val = (
            np.flatnonzero(study.folds != fold),
            np.flatnonzero(study.folds == fold),
        )
        tick = time.perf_counter()
        pt, pv, meta = fit_linear(
            kind,
            C,
            alpha,
            study.texts[fit],
            study.y[fit],
            study.texts[val],
            embeddings[fit],
            embeddings[val],
        )
        oof[val] = pv
        records.append(
            {
                "fold": fold,
                "train": evaluate(study.y[fit], (pt >= 0.5).astype(int)),
                "validation": evaluate(study.y[val], (pv >= 0.5).astype(int)),
                "runtime_seconds": time.perf_counter() - tick,
                **meta,
            }
        )
    return study.save_result(identifier, cfg, oof, records, time.perf_counter() - start)
