"""Shared, fold-local machinery for the preregistered Phase 2 ablations."""

import copy
import json
import re
import resource
import time
import warnings
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    hamming_loss,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion

from .data import CULTURES, binary_matrix
from .metrics import evaluate
from .models import MODEL_CONFIG, make_model, probabilities
from .utils import write_json

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
REPRESENTATIONS = ("word", "char", "word_char")
ALPHAS = [0.25, 1.0, 4.0]
SEED = 42


def contraction_tokens(text: str) -> list[str]:
    """Preserve internal apostrophes, normalize curly apostrophes, exclude singletons."""
    return [
        word
        for word in re.findall(r"(?u)\b\w+(?:'\w+)*\b", text.replace("\u2019", "'"))
        if len(word) >= 2
    ]


def config(
    representation="word_char", C=1.0, tokenizer="original", kind="lexical", alpha=1.0
) -> dict:
    if representation not in REPRESENTATIONS or C not in C_GRID:
        raise ValueError("Unregistered representation or C")
    if tokenizer not in ("original", "apostrophe") or kind not in (
        "lexical",
        "semantic",
        "hybrid",
    ):
        raise ValueError("Unregistered tokenizer or model kind")
    if representation == "char" and tokenizer != "original":
        raise ValueError("Character-only models have no word tokenizer")
    if alpha not in ALPHAS:
        raise ValueError("Unregistered hybrid weight")
    return {
        "kind": kind,
        "representation": representation,
        "C": float(C),
        "tokenizer": tokenizer,
        "alpha": float(alpha),
    }


def config_id(cfg: dict) -> str:
    short = {"word": "w", "char": "c", "word_char": "wc"}[cfg["representation"]]
    return f"{cfg['kind']}-{short}-{cfg['tokenizer']}-C{cfg['C']:g}-a{cfg['alpha']:g}"


def make_features(cfg: dict):
    branches = []
    for branch in ("word", "char"):
        if branch not in cfg["representation"].split("_"):
            continue
        params = copy.deepcopy(MODEL_CONFIG[branch])
        if branch == "word" and cfg["tokenizer"] == "apostrophe":
            params.update(tokenizer=contraction_tokens, token_pattern=None)
        branches.append((branch, TfidfVectorizer(**params)))
    return FeatureUnion(branches, n_jobs=1)


def feature_matrices(
    cfg, fit_texts, evaluation_texts, fit_embeddings=None, evaluation_embeddings=None
):
    counts = {"word": 0, "char": 0, "semantic": 0}
    if cfg["kind"] != "semantic":
        vectorizer = make_features(cfg)
        x_fit = vectorizer.fit_transform(fit_texts)
        x_eval = vectorizer.transform(evaluation_texts)
        for name, branch in vectorizer.transformer_list:
            counts[name] = len(branch.vocabulary_)
    if cfg["kind"] != "lexical":
        if fit_embeddings is None or evaluation_embeddings is None:
            raise ValueError("Frozen embedding cache is required")
        if len(fit_embeddings) != len(fit_texts) or len(evaluation_embeddings) != len(
            evaluation_texts
        ):
            raise ValueError("Embedding/text row alignment mismatch")
        counts["semantic"] = fit_embeddings.shape[1]
        if cfg["kind"] == "semantic":
            x_fit, x_eval = fit_embeddings, evaluation_embeddings
        else:
            # Each original lexical branch is L2-normalized. Preserve that exact
            # lexical block; match its nominal norm with the semantic block.
            weight = cfg["alpha"] * np.sqrt(len(cfg["representation"].split("_")))
            x_fit = sparse.hstack(
                [x_fit, sparse.csr_matrix(fit_embeddings * weight)], format="csr"
            )
            x_eval = sparse.hstack(
                [x_eval, sparse.csr_matrix(evaluation_embeddings * weight)],
                format="csr",
            )
    return x_fit, x_eval, counts


def new_heads(cfg):
    # Exact Phase 1 heads, changing only C. In this sklearn version l1_ratio=0
    # is the L2 setting; penalty='deprecated' is its default API placeholder.
    return make_model().named_steps["classifier"].set_params(estimator__C=cfg["C"])


def grouped_folds(labels, groups, n_splits=5) -> np.ndarray:
    y = binary_matrix(labels)
    groups = np.asarray(groups)
    if groups.shape != (len(y),):
        raise ValueError("One group ID is required per row")
    unique = np.unique(groups)
    strata = np.array(
        [
            np.r_[y[groups == g].max(axis=0), (1 - y[groups == g]).max(axis=0)]
            for g in unique
        ]
    )
    splitter = MultilabelStratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=SEED
    )
    folds = np.full(len(y), -1, dtype=int)
    for fold, (_, val_groups) in enumerate(
        splitter.split(np.zeros((len(unique), 1)), strata)
    ):
        folds[np.isin(groups, unique[val_groups])] = fold
    validate_folds(y, groups, folds, n_splits)
    return folds


def validate_folds(labels, groups, folds, n_splits=5):
    y = binary_matrix(labels)
    groups, folds = np.asarray(groups), np.asarray(folds)
    if (
        folds.shape != (len(y),)
        or groups.shape != (len(y),)
        or set(folds) != set(range(n_splits))
    ):
        raise ValueError("Invalid fold allocation")
    for group in np.unique(groups):
        if len(np.unique(folds[groups == group])) != 1:
            raise ValueError("Group crosses CV folds")
    for fold in range(n_splits):
        for mask in (folds == fold, folds != fold):
            if any(len(np.unique(y[mask, i])) != 2 for i in range(len(CULTURES))):
                raise ValueError(
                    "Every fold partition must contain both classes for each culture"
                )


def distribution(values):
    values = np.asarray(values).ravel()
    if not len(values):
        return {"count": 0}
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "quantiles": {
            str(q): float(np.quantile(values, q))
            for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
        },
        "histogram_0_to_1": np.histogram(values, bins=np.linspace(0, 1, 11))[
            0
        ].tolist(),
    }


def diagnostics(texts, labels, probs):
    y = binary_matrix(labels)
    predicted = (probs >= 0.5).astype(int)
    wrong = predicted != y
    confidence = np.maximum(probs, 1 - probs)
    result = {
        "official": evaluate(y, predicted),
        "exact_match_accuracy": float(accuracy_score(y, predicted)),
        "hamming_loss": float(hamming_loss(y, predicted)),
        "confidence": distribution(confidence),
        "confidence_correct": distribution(confidence[~wrong]),
        "confidence_wrong": distribution(confidence[wrong]),
        "probability_margin_signed": distribution(probs - 0.5),
        "probability_margin_definition": "p(toxic)-0.5; histogram bins 0..1 omit negative margins; quantiles include negatives",
        "confident_error_rate_at_0.8": float((wrong & (confidence >= 0.8)).mean()),
        "per_class": {},
        "slices": {},
    }
    for i, culture in enumerate(CULTURES):
        precision, recall, f1, support = precision_recall_fscore_support(
            y[:, i], predicted[:, i], labels=[0, 1], zero_division=0
        )
        result["per_class"][culture] = {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist(),
            "confusion_matrix": confusion_matrix(
                y[:, i], predicted[:, i], labels=[0, 1]
            ).tolist(),
        }
    positives = y.sum(axis=1)
    chars = np.array([len(t) for t in texts])
    pronoun = np.array(
        [
            bool(re.search(r"\b(?:you|your|yours|yourself|yourselves)\b", t, re.I))
            for t in texts
        ]
    )
    slices = {
        "unanimous": (positives == 0) | (positives == len(CULTURES)),
        "disputed": (positives > 0) & (positives < len(CULTURES)),
        "second_person": pronoun,
        "no_second_person": ~pronoun,
    }
    slices.update(
        {f"positive_labels_{k}": positives == k for k in range(len(CULTURES) + 1)}
    )
    for low, high in ((0, 80), (80, 120), (120, 160), (160, 1000000)):
        slices[f"characters_{low}_{high}"] = (chars >= low) & (chars < high)
    for name, mask in slices.items():
        if not mask.any():
            result["slices"][name] = {"rows": 0}
            continue
        negatives = (y[mask] == 0).sum(axis=0)
        fp = ((y[mask] == 0) & (predicted[mask] == 1)).sum(axis=0)
        result["slices"][name] = {
            "rows": int(mask.sum()),
            "official": evaluate(y[mask], predicted[mask]),
            "label_error_rate": float(wrong[mask].mean()),
            "row_error_rate": float(wrong[mask].any(axis=1).mean()),
            "false_positives": fp.tolist(),
            "negative_denominators": negatives.tolist(),
            "false_positive_rates": [
                float(a / b) if b else None for a, b in zip(fp, negatives)
            ],
        }
    return result


def simpler_key(cfg):
    kind = {"lexical": 0, "semantic": 1, "hybrid": 2}[cfg["kind"]]
    representation = {"word": 0, "char": 1, "word_char": 2}[cfg["representation"]]
    return (
        kind,
        representation if kind != 1 else 0,
        cfg["tokenizer"] != "original",
        cfg["C"],
        abs(np.log(cfg["alpha"])),
        cfg["alpha"],
    )


def select_one_se(results):
    """Primary: mean CV F1. Within best mean minus its SE, prefer simplicity."""
    if not results:
        raise ValueError("No selection candidates")
    best = max(results, key=lambda r: r["mean_cv_f1"])
    cutoff = best["mean_cv_f1"] - best["se_cv_f1"]
    eligible = [r for r in results if r["mean_cv_f1"] >= cutoff - 1e-12]
    chosen = min(eligible, key=lambda r: simpler_key(r["config"]))
    return chosen, {
        "best_mean_config": best["config_id"],
        "best_mean": best["mean_cv_f1"],
        "best_standard_error": best["se_cv_f1"],
        "cutoff": cutoff,
        "eligible": [r["config_id"] for r in eligible],
        "selected": chosen["config_id"],
        "limitation": "One-SE simplicity heuristic; dependent folds and reused selection data preclude a significance claim",
    }


def evaluate_candidate(
    cfg,
    texts,
    labels,
    row_ids,
    groups,
    folds,
    output: Path,
    manifest_sha: str,
    embeddings=None,
):
    identifier = config_id(cfg)
    result_path = output / "configurations" / f"{identifier}.json"
    pred_path = output / "predictions" / f"{identifier}.npz"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result.get("status") == "completed":
            if result["config"] != cfg or result["manifest_sha256"] != manifest_sha:
                raise ValueError("Cached configuration/protocol mismatch")
            with np.load(pred_path) as z:
                if not (
                    np.array_equal(z["row_ids"], row_ids)
                    and np.array_equal(z["fold_ids"], folds)
                    and np.array_equal(z["y_true"], labels)
                    and np.isfinite(z["probabilities"]).all()
                    and np.array_equal(
                        z["predictions"], (z["probabilities"] >= 0.5).astype(int)
                    )
                    and evaluate(z["y_true"], z["predictions"]) == result["pooled_oof"]
                ):
                    raise ValueError("Cached OOF artifact failed verification")
            return result
    start = time.perf_counter()
    record = {
        "config_id": identifier,
        "config": cfg,
        "manifest_sha256": manifest_sha,
        "status": "running",
    }
    write_json(result_path, record)
    fold_records = []
    oof = np.full(labels.shape, np.nan, dtype=float)
    try:
        for fold in sorted(np.unique(folds)):
            fit, val = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            tick = time.perf_counter()
            xf, xv, counts = feature_matrices(
                cfg,
                texts[fit],
                texts[val],
                embeddings[fit] if embeddings is not None else None,
                embeddings[val] if embeddings is not None else None,
            )
            heads = new_heads(cfg)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                heads.fit(xf, labels[fit])
            fit_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            train_probs = probabilities(heads, xf)
            train_inference_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            val_probs = probabilities(heads, xv)
            val_inference_seconds = time.perf_counter() - tick
            oof[val] = val_probs
            fold_records.append(
                {
                    "fold": int(fold),
                    "training_rows": len(fit),
                    "validation_rows": len(val),
                    "train": evaluate(labels[fit], (train_probs >= 0.5).astype(int)),
                    "validation": evaluate(labels[val], (val_probs >= 0.5).astype(int)),
                    "feature_counts": counts,
                    "total_dimensions": int(xf.shape[1]),
                    "coefficient_l2_norms": [
                        float(np.linalg.norm(head.coef_)) for head in heads.estimators_
                    ],
                    "fit_seconds": fit_seconds,
                    "train_inference_seconds": train_inference_seconds,
                    "validation_inference_seconds": val_inference_seconds,
                    "optimizer_iterations": [
                        head.n_iter_.tolist() for head in heads.estimators_
                    ],
                }
            )
        if not np.isfinite(oof).all():
            raise ValueError(
                "Every fitting row must receive one finite OOF probability vector"
            )
        predicted = (oof >= 0.5).astype(int)
        train_scores = [r["train"]["macro_f1"] for r in fold_records]
        val_scores = [r["validation"]["macro_f1"] for r in fold_records]
        record.update(
            {
                "status": "completed",
                "folds": fold_records,
                "mean_train_f1": float(np.mean(train_scores)),
                "mean_cv_f1": float(np.mean(val_scores)),
                "std_cv_f1": float(np.std(val_scores, ddof=1)),
                "se_cv_f1": float(
                    np.std(val_scores, ddof=1) / np.sqrt(len(val_scores))
                ),
                "generalization_gap": float(
                    np.mean(train_scores) - np.mean(val_scores)
                ),
                "pooled_oof": evaluate(labels, predicted),
                "diagnostics": diagnostics(texts, labels, oof),
                "runtime_seconds": time.perf_counter() - start,
                "process_peak_rss_bytes": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                ),
                "memory_note": "macOS process peak RSS; cumulative process peak, not incremental per-model memory",
            }
        )
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pred_path,
            row_ids=row_ids,
            fold_ids=folds,
            group_ids=groups,
            y_true=labels,
            predictions=predicted,
            probabilities=oof,
            config_id=np.array(identifier),
        )
        write_json(result_path, record)
        print(
            f"{identifier}: CV {record['mean_cv_f1']:.6f} +/- {record['std_cv_f1']:.6f}; train {record['mean_train_f1']:.6f}",
            flush=True,
        )
        return record
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(result_path, record)
        raise


def paired_comparison(labels, baseline, candidate, groups, folds, repetitions=1000):
    y = binary_matrix(labels)
    base_correct, candidate_correct = baseline == y, candidate == y
    transitions = {
        "both_correct": base_correct & candidate_correct,
        "baseline_wrong_candidate_correct": ~base_correct & candidate_correct,
        "baseline_correct_candidate_wrong": base_correct & ~candidate_correct,
        "both_wrong": ~base_correct & ~candidate_correct,
    }
    rng = np.random.RandomState(SEED)
    fold_groups = [np.unique(groups[folds == fold]) for fold in np.unique(folds)]
    members = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    deltas = []
    for _ in range(repetitions):
        sampled = np.concatenate(
            [
                np.concatenate(
                    [members[g] for g in rng.choice(gs, len(gs), replace=True)]
                )
                for gs in fold_groups
            ]
        )
        deltas.append(
            evaluate(y[sampled], candidate[sampled])["macro_f1"]
            - evaluate(y[sampled], baseline[sampled])["macro_f1"]
        )
    fold_deltas = [
        evaluate(y[folds == f], candidate[folds == f])["macro_f1"]
        - evaluate(y[folds == f], baseline[folds == f])["macro_f1"]
        for f in np.unique(folds)
    ]
    base_row, candidate_row = base_correct.all(axis=1), candidate_correct.all(axis=1)
    return {
        "label_transitions": {
            name: int(mask.sum()) for name, mask in transitions.items()
        },
        "exact_row_transitions": {
            "both_correct": int((base_row & candidate_row).sum()),
            "baseline_wrong_candidate_correct": int((~base_row & candidate_row).sum()),
            "baseline_correct_candidate_wrong": int((base_row & ~candidate_row).sum()),
            "both_wrong": int((~base_row & ~candidate_row).sum()),
        },
        "per_culture_transitions": {
            name: dict(zip(CULTURES, mask.sum(axis=0).tolist()))
            for name, mask in transitions.items()
        },
        "fold_deltas": fold_deltas,
        "folds_improved": int((np.array(fold_deltas) > 0).sum()),
        "pooled_delta": evaluate(y, candidate)["macro_f1"]
        - evaluate(y, baseline)["macro_f1"],
        "bootstrap": {
            "repetitions": repetitions,
            "seed": SEED,
            "unit": "near-duplicate group, sampled within fold",
            "percentile_95_interval": np.quantile(deltas, [0.025, 0.975]).tolist(),
            "fraction_delta_positive": float((np.array(deltas) > 0).mean()),
            "limitations": "Conditional descriptive interval; reused folds, overlapping training sets, hyperparameter selection and multiple comparisons invalidate independent-confirmatory interpretations",
        },
    }
