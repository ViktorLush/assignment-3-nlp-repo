"""Comparison tables and descriptive error summaries for saved Phase 4 predictions."""

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    hamming_loss,
    precision_recall_fscore_support,
)

from ..data import CULTURES, binary_matrix
from ..metrics import evaluate
from ..utils import read_json, write_json
from .protocol import METHODS, PRIOR_HYBRID_ID, PRIOR_HYBRID_MEAN_F1, method_configs


def diagnostics(texts, labels, predictions, extra_slices=None):
    y = binary_matrix(labels)
    pred = binary_matrix(predictions, rows=len(y))
    positives = y.sum(1)
    chars = np.array([len(t) for t in texts])
    masks = {
        "unanimous": (positives == 0) | (positives == 5),
        "disputed": (positives > 0) & (positives < 5),
    }
    masks.update({f"positive_labels_{k}": positives == k for k in range(6)})
    masks.update(
        {
            f"characters_{low}_{high}": (chars >= low) & (chars < high)
            for low, high in ((0, 80), (80, 120), (120, 160), (160, 1_000_000))
        }
    )
    masks.update(extra_slices or {})
    per_class = {}
    for i, culture in enumerate(CULTURES):
        precision, recall, f1, support = precision_recall_fscore_support(
            y[:, i], pred[:, i], labels=[0, 1], zero_division=0
        )
        per_class[culture] = dict(
            precision=precision.tolist(),
            recall=recall.tolist(),
            f1=f1.tolist(),
            support=support.tolist(),
            confusion_matrix=confusion_matrix(y[:, i], pred[:, i], labels=[0, 1]).tolist(),
        )
    return dict(
        pooled_oof=evaluate(y, pred),
        exact_match_accuracy=float(accuracy_score(y, pred)),
        hamming_loss=float(hamming_loss(y, pred)),
        per_class=per_class,
        slices={
            name: dict(
                rows=int(mask.sum()),
                metric=evaluate(y[mask], pred[mask]) if mask.any() else None,
            )
            for name, mask in masks.items()
        },
    )


def paired_analysis(y, candidate, baseline, groups, folds, *, resamples=1000):
    """Resample complete near-duplicate groups within each fold.

    The interval describes the saved out-of-fold predictions after selection.
    It is not an independent significance test.
    """
    rng = np.random.default_rng(42)
    y = binary_matrix(y)
    candidate = binary_matrix(candidate, rows=len(y))
    baseline = binary_matrix(baseline, rows=len(y))
    groups, folds = np.asarray(groups), np.asarray(folds)
    blocks = [
        [np.flatnonzero((groups == g) & (folds == f)) for g in np.unique(groups[folds == f])]
        for f in np.unique(folds)
    ]
    deltas = []
    for _ in range(resamples):
        sample = np.concatenate(
            [group[int(j)] for group in blocks for j in rng.integers(0, len(group), len(group))]
        )
        deltas.append(
            evaluate(y[sample], candidate[sample])["macro_f1"]
            - evaluate(y[sample], baseline[sample])["macro_f1"]
        )
    correct, prior = candidate == y, baseline == y
    transitions = {
        "corrected": correct & ~prior,
        "introduced": ~correct & prior,
        "shared_errors": ~correct & ~prior,
        "both_correct": correct & prior,
    }
    return dict(
        label_transitions={k: int(v.sum()) for k, v in transitions.items()},
        per_culture_transitions={
            culture: {k: int(v[:, i].sum()) for k, v in transitions.items()}
            for i, culture in enumerate(CULTURES)
        },
        pooled_delta=evaluate(y, candidate)["macro_f1"] - evaluate(y, baseline)["macro_f1"],
        descriptive_95_interval=np.quantile(deltas, [0.025, 0.975]).tolist(),
        resamples=resamples,
        caveat=(
            "Conditional on reused out-of-fold predictions after model selection. "
            "Overlapping training sets and multiple comparisons prevent an independent claim."
        ),
    )


def _baseline(root, ids):
    path = Path(root) / "artifacts/phase3/predictions" / f"{PRIOR_HYBRID_ID}.npz"
    if not path.exists():
        return None
    with np.load(path) as stored:
        order = {int(row_id): position for position, row_id in enumerate(stored["row_ids"])}
        if any(int(row_id) not in order for row_id in ids):
            return None
        return binary_matrix(stored["predictions"][[order[int(row_id)] for row_id in ids]])


def _cell(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return "—" if value is None else str(value)


def write_report(experiment):
    """Write comparison.md from completed configuration files. Does not call a model."""
    output = Path(experiment.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [
        dict(
            method="prior",
            config_id=PRIOR_HYBRID_ID,
            status="completed Phase 3 reference",
            mean_cv_f1=PRIOR_HYBRID_MEAN_F1,
            std_cv_f1=None,
        )
    ]
    baseline = _baseline(experiment.root, experiment.ids)
    for method in METHODS:
        for cfg in method_configs(method):
            path = output / method / "configurations" / f"{cfg['id']}.json"
            if not path.exists():
                done = list((output / method / "folds" / cfg["id"]).glob("*.json"))
                rows.append(
                    dict(
                        method=method,
                        config_id=cfg["id"],
                        status="not_completed",
                        folds_completed=len(done),
                        mean_cv_f1=None,
                        std_cv_f1=None,
                    )
                )
                continue
            result = read_json(path)
            row = dict(
                method=method,
                config_id=cfg["id"],
                status=result["status"],
                mean_cv_f1=result["mean_cv_f1"],
                std_cv_f1=result["std_cv_f1"],
                **result["per_culture"],
            )
            prediction_path = output / method / "predictions" / f"{cfg['id']}.npz"
            if prediction_path.exists():
                from .experiment import read_predictions

                predicted = read_predictions(
                    prediction_path,
                    experiment.ids,
                    experiment.folds,
                    experiment.groups,
                    experiment.y,
                )
                summary = diagnostics(experiment.texts, experiment.y, predicted)
                if baseline is not None:
                    summary["paired_prior_hybrid"] = paired_analysis(
                        experiment.y,
                        predicted,
                        baseline,
                        experiment.groups,
                        experiment.folds,
                    )
                write_json(output / method / "diagnostics" / f"{cfg['id']}.json", summary)
                row["exact_match"] = summary["exact_match_accuracy"]
            rows.append(row)
    columns = ["method", "config_id", "status", "mean_cv_f1", "std_cv_f1", *CULTURES, "exact_match"]
    table = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for row in rows:
        table.append("| " + " | ".join(_cell(row.get(column)) for column in columns) + " |")
    completed = [row for row in rows if row["method"] != "prior" and row.get("mean_cv_f1") is not None]
    if completed:
        best = max(completed, key=lambda row: row["mean_cv_f1"])
        advice = (
            f"Highest Phase 4 selection score in this directory: {best['config_id']} "
            f"({best['mean_cv_f1']:.4f}). "
        )
        if best["mean_cv_f1"] <= PRIOR_HYBRID_MEAN_F1:
            advice += (
                f"It does not exceed the recorded {PRIOR_HYBRID_ID} mean of {PRIOR_HYBRID_MEAN_F1:.4f}. "
                "The previous hybrid remains the completed-model recommendation."
            )
        else:
            advice += (
                "This exceeds the recorded Phase 3 hybrid mean on the same 799-row grouped CV. "
                "It is still a reused selection score, not an independent test score, and it is not a CodaBench result."
            )
    else:
        advice = "No Phase 4 configuration in this directory has completed all five folds."
    text = "\n".join(
        [
            "# Phase 4 comparison",
            "",
            "Scores are mean grouped-CV macro-F1 on the frozen 799-row fitting partition. "
            "The 201 previously inspected rows are excluded from this comparison. "
            f"The Phase 3 reference {PRIOR_HYBRID_ID} is quoted from its saved result, not refit here.",
            "",
            advice,
            "",
            *table,
            "",
        ]
    )
    path = output / "comparison.md"
    path.write_text(text, encoding="utf-8")
    return path
