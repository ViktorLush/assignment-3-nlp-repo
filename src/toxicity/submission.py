"""One refit/predict/export entry point; never runs a CV study or uploads data."""

import argparse
import logging
import os
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .data import CULTURES, load_test, load_train, sha256
from .export import export_submission, validate_submission
from .linear import fit_linear
from .models import check_probabilities
from .utils import read_json, utc_now, write_json

LOGGER = logging.getLogger(__name__)


def select_model(root, model):
    """Freeze an existing evaluated configuration, before reading test inputs."""
    if model == "phase2":
        selection = read_json(root / "artifacts/phase2/model_selection.json")
        result = read_json(
            root
            / f"artifacts/phase2/configurations/{selection['selected_config']}.json"
        )
        if result["config"] != selection["config"] or result["status"] != "completed":
            raise ValueError("Phase 2 frozen selection is inconsistent")
        return result
    from .phase3_core import Study
    from .phase3_final import completed, select_global

    study = Study(root)
    study.verify_preservation()
    result = select_global(completed(study))
    if result["config"]["kind"] not in ("semantic", "hybrid") or not result[
        "config_id"
    ].startswith("qwen-"):
        raise ValueError("Best completed model is not a supported frozen Qwen model")
    study.cached(result["config_id"], result["config"])
    return result


def predict_selected(root, result, train_texts, labels, test_texts):
    cfg = result["config"]
    if cfg["kind"] == "lexical":
        from .phase2_core import feature_matrices, new_heads, probabilities

        xf, xv, counts = feature_matrices(cfg, train_texts, test_texts)
        with threadpool_limits(limits=1):
            heads = new_heads(cfg).fit(xf, labels)
            probs = probabilities(heads, xv)
        return probs, {
            "feature_counts": counts,
            "dimensions": xf.shape[1],
            "device": "cpu",
        }
    from .embeddings import encode_qwen
    from .runtime import device

    manifest = read_json(root / "artifacts/phase3/experiment_manifest.json")
    options = {
        "checkpoint": manifest["models"]["qwen"],
        "spec": manifest["EXP-08"],
        "cache_dir": root / "artifacts/phase3/cache/embeddings",
        "checkpoint_cache": os.environ.get(
            "PHASE3_CHECKPOINT_CACHE", str(root / "artifacts/phase3/cache/checkpoints")
        ),
    }
    LOGGER.info(
        "Encoding official train/test texts with the frozen Qwen checkpoint (%s).",
        device(),
    )
    ef = encode_qwen(train_texts, np.arange(len(train_texts)), tag="all1000", **options)
    ev = encode_qwen(test_texts, np.arange(len(test_texts)), tag="test1000", **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        _, probs, meta = fit_linear(
            cfg["kind"], cfg["C"], cfg["alpha"], train_texts, labels, test_texts, ef, ev
        )
    return probs, {
        **meta,
        "versions": {
            name: version(name) for name in ("torch", "transformers", "huggingface-hub")
        },
        "encoder": options["checkpoint"],
        "encoder_settings": options["spec"],
        "device": device(),
        "normalization": "Unit complete lexical block; unit embedding block times alpha; sparse concatenation",
    }


def make_submission(root, *, model="best", output=None):
    root = Path(root).resolve()
    output = Path(output or root / f"artifacts/submission_{model}.zip").resolve()
    # Old competition examples, data, and evaluated-study archives are immutable.
    if output.suffix != ".zip" or output.parent != root / "artifacts":
        raise ValueError("Choose a separate .zip directly under artifacts/")
    if output.name in ("submission.zip", "submission_final.zip"):
        raise ValueError("Historical submission archives must remain unchanged")
    directory = root / "artifacts/submissions" / model
    train_path, test_path = root / "data/public_data/train.csv", root / "data/test.csv"
    result = select_model(root, model)
    fingerprints = {"train": sha256(train_path), "test": sha256(test_path)}
    expected = read_json(root / "artifacts/phase1/data_audit.json")["fingerprints"]
    if fingerprints != expected:
        raise ValueError("Official data fingerprints changed")
    selection = {
        "selected_config": result["config_id"],
        "config": result["config"],
        "cv_mean_f1": result["mean_cv_f1"],
        "cv_std_f1": result["std_cv_f1"],
        "frozen_at_utc": utc_now(),
        "fingerprints": fingerprints,
        "authorization": "Owner requested submission from the best completed model after stopping further local experiments.",
        "scope": "Completed configurations only; interrupted culture-conditioned run excluded. No new CV, holdout evaluation or threshold tuning. The full Phase 3 study remains incomplete.",
        "cultures": list(CULTURES),
        "threshold": 0.5,
    }
    record_path = directory / "run.json"
    previous = read_json(record_path) if record_path.exists() else None
    if previous and previous.get("status") == "completed" and output.exists():
        if (
            previous["selection"]["config"] != selection["config"]
            or previous["selection"]["fingerprints"] != fingerprints
        ):
            raise ValueError(
                "Existing submission was generated with a different method or dataset"
            )
        verification = validate_submission(output, load_test(test_path)["Input Data"])
        if verification["sha256"] != previous["verification"]["sha256"]:
            raise ValueError("Previously generated archive changed")
        LOGGER.info("Verified existing submission: %s", output)
        return previous
    # The decision is persisted before any test inference.
    write_json(directory / "selection.json", selection)
    record = {
        "status": "running",
        "selection": selection,
        "command": sys.orig_argv,
        "started_at_utc": utc_now(),
        "output": str(output.relative_to(root)),
        "versions": {name: version(name) for name in ("numpy", "scikit-learn")},
        "source_sha256": {
            str(p.relative_to(root)): sha256(p)
            for p in (root / "src/toxicity").glob("*.py")
        },
    }
    write_json(record_path, record)
    started = time.perf_counter()
    try:
        train, labels = load_train(train_path)
        test = load_test(test_path)
        if len(train) != 1000 or len(test) != 1000:
            raise ValueError("Expected exactly 1000 official train and test rows")
        LOGGER.info(
            "Selected %s (CV F1 %.4f); refitting five linear heads.",
            result["config_id"],
            result["mean_cv_f1"],
        )
        probs, meta = predict_selected(
            root,
            result,
            train["Input Data"].to_numpy(),
            labels,
            test["Input Data"].to_numpy(),
        )
        check_probabilities(probs, len(test))
        predicted = (probs >= 0.5).astype(np.int64)
        export_submission(output, test["Input Data"], predicted)
        verification = validate_submission(output, load_test(test_path)["Input Data"])
        if fingerprints != {"train": sha256(train_path), "test": sha256(test_path)}:
            raise ValueError("Data changed during inference")
        np.savez_compressed(
            directory / "predictions.npz",
            row_ids=np.arange(len(test)),
            probabilities=probs,
            predictions=predicted,
            cultures=np.asarray(CULTURES),
        )
        record.update(
            status="completed",
            finished_at_utc=utc_now(),
            runtime_seconds=time.perf_counter() - started,
            fit_rows=len(train),
            model=meta,
            verification=verification,
            upload_status="not uploaded",
        )
        LOGGER.info(
            "Verified ZIP: %s (%d rows, one CSV).", output, verification["rows"]
        )
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(record_path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--model", choices=("best", "phase2"), default="best")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--verbose", action="store_true", help="Show model/cache progress"
    )
    args = parser.parse_args()
    if args.model == "best":
        from .runtime import configure_logging

        configure_logging(args.verbose)
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    make_submission(args.root, model=args.model, output=args.output)


if __name__ == "__main__":
    main()
