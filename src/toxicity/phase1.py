"""Run the train-only audit, fixed holdout baselines, full-train refit and export.

Usage from repository root: PYTHONPATH=src python -m toxicity.phase1
"""

import argparse
import json
import random
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .data import CULTURES, load_test, load_train, sha256
from .exploration import duplicate_groups, length_summary, plot_eda, train_eda
from .export import export_submission, validate_submission
from .metrics import evaluate
from .models import MODEL_CONFIG, make_model, predict
from .utils import environment, utc_now, write_json
from .validation import SPLIT_CONFIG, make_split, split_diagnostics, validate_split

EXPECTED_HASHES = {
    "train": "183ae70b5600a97dfe2a783bd1287c293e88680e06fefd0632bbf878e0739748",
    "test": "5f659c69a4adf7cced8c3d3d34cffd36e8df4650d72ac70536241c61454b616f",
}


def error_summary(y_true, y_pred, indices) -> dict:
    agrees = np.all(y_true == y_true[:, :1], axis=1)
    return {
        "confusion_matrices": {
            culture: confusion_matrix(
                y_true[:, i], y_pred[:, i], labels=[0, 1]
            ).tolist()
            for i, culture in enumerate(CULTURES)
        },
        "confusion_matrix_order": "rows=true [0,1], columns=predicted [0,1]",
        "per_row_error_counts": np.bincount(
            (y_true != y_pred).sum(axis=1), minlength=6
        ).tolist(),
        "dataset_row_indices_with_any_error": np.asarray(indices)[
            (y_true != y_pred).any(axis=1)
        ].tolist(),
        "agreement_slices": {
            name: {
                "rows": int(mask.sum()),
                "metric": evaluate(y_true[mask], y_pred[mask]) if mask.any() else None,
            }
            for name, mask in [
                ("all_targets_agree", agrees),
                ("targets_disagree", ~agrees),
            ]
        },
        "limitation": "Aggregate error analysis only; no manually reviewed semantic error categories yet. Slice F1 uses both classes even if one is absent.",
    }


def run(args) -> dict:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    run_record = {
        "started_at_utc": utc_now(),
        "status": "running",
        "invocation": sys.orig_argv,
        "arguments": vars(args),
        "split_config": SPLIT_CONFIG,
        "model_config": MODEL_CONFIG,
        "source_sha256": {
            path.name: sha256(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "experiments": [],
        "environment": environment(),
    }
    write_json(output / "run.json", run_record)
    started = time.perf_counter()
    try:
        train, labels = load_train(args.train)
        test = load_test(args.test)
        raw_test_texts = tuple(test["Input Data"])
        texts = train["Input Data"].to_numpy(copy=True)
        if len(train) != 1000 or len(test) != 1000:
            raise ValueError(
                "This assignment expects exactly 1,000 train and 1,000 test rows"
            )
        overlap = set(texts) & set(raw_test_texts)
        if overlap:
            raise ValueError(
                "Exact train/test overlap detected; resolve before modeling"
            )
        hashes = {"train": sha256(args.train), "test": sha256(args.test)}
        run_record["fingerprints"] = hashes
        groups, near = duplicate_groups(texts)
        eda = train_eda(texts, labels, near)
        write_json(output / "train_eda.json", eda)
        examples = []
        for path, constant in [(args.sample_ones, 1), (args.sample_zeros, 0)]:
            sample, sample_labels = load_train(path)
            if (
                tuple(sample["Input Data"]) != raw_test_texts
                or not (sample_labels == constant).all()
            ):
                raise ValueError(f"Example submission contract mismatch: {path}")
            examples.append(
                {
                    "path": path,
                    "constant": constant,
                    "matches_test_order": True,
                    "sha256": sha256(path),
                }
            )
        initial_checks = {
            "fingerprints": hashes == EXPECTED_HASHES,
            "train_shape": train.shape == (1000, 2),
            "test_shape": test.shape == (1000, 2),
            "positive_counts": (labels.sum(axis=0) == 500).all().item(),
            "combinations": eda["combination_count"] == 32
            and eda["rarest_combination_count"] == 3,
            "positive_labels_per_text": eda["positive_labels_per_text"]
            == [167, 166, 167, 167, 166, 167],
            "agreement": eda["all_labels_agree"] == 334
            and eda["labels_disagree"] == 666,
            "train_lengths": all(
                eda["lengths"]["characters"][k] == v
                for k, v in {
                    "min": 36,
                    "median": 114.0,
                    "max": 254,
                    "mean": 121.459,
                }.items()
            ),
            "train_word_lengths": all(
                eda["lengths"]["whitespace_words"][k] == v
                for k, v in {"min": 6, "median": 21.0, "max": 47}.items()
            ),
            "train_correlations": bool(
                np.isclose(eda["pearson_label_correlations"][1][3], 0.436)
                and np.isclose(eda["pearson_label_correlations"][3][4], 0.128)
            ),
        }
        test_lengths = length_summary(raw_test_texts)
        initial_checks["test_lengths"] = all(
            test_lengths["characters"][k] == v
            for k, v in {
                "min": 36,
                "median": 115.0,
                "max": 245,
                "mean": 122.278,
            }.items()
        )
        audit = {
            "fingerprints": hashes,
            "expected_fingerprints": EXPECTED_HASHES,
            "initial_audit_checks": initial_checks,
            "all_initial_checks_match": all(initial_checks.values()),
            "train_shape": list(train.shape),
            "test_shape": list(test.shape),
            "blank_texts": {"train": 0, "test": 0},
            "exact_duplicates": {"train": 0, "test": 0},
            "exact_train_test_overlap": len(overlap),
            "test_blank_labels": True,
            "test_lengths_integrity_only": test_lengths,
            "example_submissions": examples,
            "test_use": "Integrity checks and one final inference call per frozen-method run only; no model selection or fitting",
        }
        write_json(output / "data_audit.json", audit)
        # Fail visibly if supplied inputs change rather than reporting the old audit.
        if not audit["all_initial_checks_match"]:
            raise ValueError(
                "Data differ from the documented initial audit; inspect data_audit.json before proceeding"
            )

        fitting, validation = make_split(labels, groups)
        split = {
            "train_sha256": hashes["train"],
            "config": SPLIT_CONFIG,
            "near_duplicate_config": near["config"],
            "group_ids": groups.tolist(),
            "fitting_indices": fitting.tolist(),
            "validation_indices": validation.tolist(),
        }
        split_path = output / "split.json"
        if split_path.exists():
            previous = json.loads(split_path.read_text())
            if previous != split:
                raise ValueError(
                    "Saved split differs; use a new output directory for a new protocol"
                )
        write_json(split_path, split)
        validate_split(labels, groups, fitting, validation)
        diagnostics = split_diagnostics(texts, labels, groups, fitting, validation)
        write_json(output / "split_diagnostics.json", diagnostics)
        plot_eda(texts, eda, output / "train_eda.png")

        results = []
        for value in (0, 1):
            tick = time.perf_counter()
            predicted = np.full((len(validation), len(CULTURES)), value, dtype=np.int64)
            entry = {
                "method": f"constant_{value}",
                "status": "completed",
                "split": SPLIT_CONFIG["name"],
                "config": {"value": value, "learned_parameters": 0},
                "metric": evaluate(labels[validation], predicted),
                "seconds": time.perf_counter() - tick,
            }
            results.append(entry)
            run_record["experiments"].append(entry)
            write_json(output / "run.json", run_record)

        model = make_model()
        tick = time.perf_counter()
        # Convergence problems invalidate a completed baseline; never hide them.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(texts[fitting], labels[fitting])
        validation_prediction = predict(model, texts[validation])
        entry = {
            "method": "tfidf_word_char_lr",
            "status": "completed",
            "split": SPLIT_CONFIG["name"],
            "config": MODEL_CONFIG,
            "metric": evaluate(labels[validation], validation_prediction),
            "seconds": time.perf_counter() - tick,
            "feature_counts": {
                name: len(vectorizer.vocabulary_)
                for name, vectorizer in model.named_steps["features"].transformer_list
            },
            "optimizer_iterations": [
                est.n_iter_.tolist()
                for est in model.named_steps["classifier"].estimators_
            ],
        }
        results.append(entry)
        run_record["experiments"].append(entry)
        write_json(output / "run.json", run_record)
        write_json(output / "metrics.json", results)
        np.savez_compressed(
            output / "validation_predictions.npz",
            row_indices=validation,
            y_true=labels[validation],
            y_pred=validation_prediction,
        )
        write_json(
            output / "validation_errors.json",
            error_summary(labels[validation], validation_prediction, validation),
        )

        chosen = max(results, key=lambda row: row["metric"]["macro_f1"])
        selection = {
            "method": chosen["method"],
            "selected_at_utc": utc_now(),
            "split": SPLIT_CONFIG["name"],
            "criterion": "Largest holdout Macro F1; ties use listed order",
            "candidates": [r["method"] for r in results],
            "config": chosen["config"],
            "threshold_tuning": False,
            "holdout_score_role": "Selection score; no independent post-selection performance estimate",
            "scope": "Phase 1 baseline candidate, to be reassessed using train-only evidence in Phase 2",
            "refit": "Fit fresh feature union and five classifiers on all 1,000 labeled rows; transfer fixed 0.5 thresholds unchanged",
        }
        # Freeze the candidate before full-train refitting and test inference.
        write_json(output / "model_selection.json", selection)
        if sha256(args.test) != hashes["test"] or sha256(args.train) != hashes["train"]:
            raise ValueError("Inputs changed during execution")
        tick = time.perf_counter()
        if chosen["method"] == "tfidf_word_char_lr":
            final_model = make_model()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                final_model.fit(texts, labels)
            test_prediction = predict(final_model, raw_test_texts)
        else:
            test_prediction = np.full(
                (len(raw_test_texts), len(CULTURES)),
                chosen["config"]["value"],
                dtype=np.int64,
            )
        export = export_submission(args.submission, raw_test_texts, test_prediction)
        export["independent_reopen"] = validate_submission(
            args.submission, load_test(args.test)["Input Data"]
        )
        export["method"] = chosen["method"]
        export["full_train_refit_and_inference_seconds"] = time.perf_counter() - tick
        export["competition_submission"] = (
            "Not uploaded; hidden-test score and evidence pending"
        )
        write_json(output / "export_validation.json", export)
        run_record.update(
            {
                "status": "completed",
                "finished_at_utc": utc_now(),
                "elapsed_seconds": time.perf_counter() - started,
                "split": SPLIT_CONFIG["name"],
                "chosen_method": chosen["method"],
                "submission": str(args.submission),
                "submission_sha256": export["sha256"],
            }
        )
        print(
            json.dumps(
                {
                    "status": "completed",
                    "fitting_rows": len(fitting),
                    "validation_rows": len(validation),
                    "results": [
                        {"method": r["method"], **r["metric"]} for r in results
                    ],
                    "chosen_method": chosen["method"],
                    "submission": args.submission,
                },
                indent=2,
            )
        )
        return run_record
    except Exception:
        run_record.update(
            {
                "status": "failed",
                "finished_at_utc": utc_now(),
                "elapsed_seconds": time.perf_counter() - started,
                "error": traceback.format_exc(),
            }
        )
        raise
    finally:
        write_json(output / "run.json", run_record)
        with (output / "run_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(run_record, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/public_data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--sample-ones", default="data/submission.csv")
    parser.add_argument("--sample-zeros", default="data/submission-2.csv")
    parser.add_argument("--output", default="artifacts/phase1")
    parser.add_argument("--submission", default="artifacts/submission.zip")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
