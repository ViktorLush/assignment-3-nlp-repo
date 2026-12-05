"""Refit the frozen Phase 2 selection and export a separately requested final ZIP.

Run from the repository root with: .venv/bin/python scripts/make_final_submission.py
No model selection, threshold tuning or competition upload is performed.
"""

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from toxicity.data import CULTURES, load_test, load_train, sha256
from toxicity.export import export_submission, validate_submission
from toxicity.models import MODEL_CONFIG
from toxicity.phase1 import environment, utc_now, write_json
from toxicity.phase2_core import config_id, feature_matrices, new_heads, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/public_data/train.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "data/test.csv")
    parser.add_argument("--selection", type=Path, default=ROOT / "artifacts/phase2/model_selection.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/submission_final.zip")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "artifacts/final_submission")
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    cfg = selection["config"]
    if cfg["kind"] != "lexical" or config_id(cfg) != selection["selected_config"]:
        raise ValueError("This exporter requires the unchanged frozen lexical selection")
    protected = {str(path): sha256(path) for directory in (ROOT / "artifacts/phase1", ROOT / "artifacts/phase2")
                 for path in directory.rglob("*") if path.is_file() and "cache" not in path.relative_to(directory).parts}
    protected[str(ROOT / "artifacts/submission.zip")] = sha256(ROOT / "artifacts/submission.zip")
    forbidden = {Path(path).resolve() for path in protected}
    if args.output.resolve() in forbidden:
        raise ValueError("Choose a separate final ZIP path; existing study artifacts are protected")
    record = {"status": "running", "started_at_utc": utc_now(), "invocation": sys.orig_argv,
              "authorization": "User explicitly requested a final CodaBench ZIP after the completed Phase 2 study; this export does not alter its selection rule or historical export decision.",
              "config_id": selection["selected_config"], "config": cfg,
              "selection_sha256": sha256(args.selection), "threshold": .5, "cultures": CULTURES,
              "model_settings": {
                  "features": {branch: MODEL_CONFIG[branch] for branch in cfg["representation"].split("_")},
                  "logistic_regression": {**MODEL_CONFIG["logistic_regression"], "C": cfg["C"]},
                  "threshold": .5},
              "environment": environment(),
              "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
                                [Path(__file__), ROOT / "src/toxicity/phase2_core.py", ROOT / "src/toxicity/models.py",
                                 ROOT / "src/toxicity/data.py", ROOT / "src/toxicity/export.py"]}}
    record_path = args.log_dir / "run.json"
    write_json(record_path, record)
    start = time.perf_counter()
    try:
        train, labels = load_train(args.train)
        test = load_test(args.test)
        texts, raw_test = train["Input Data"].to_numpy(), tuple(test["Input Data"])
        if len(train) != 1000 or len(test) != 1000:
            raise ValueError("Expected exactly 1,000 labeled training and 1,000 test rows")
        fingerprints = {"train": sha256(args.train), "test": sha256(args.test)}
        split = json.loads((ROOT / "artifacts/phase1/split.json").read_text())
        audit = json.loads((ROOT / "artifacts/phase1/data_audit.json").read_text())
        if fingerprints["train"] != split["train_sha256"] or fingerprints != audit["fingerprints"]:
            raise ValueError("Data fingerprints differ from the verified study inputs")
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            tick = time.perf_counter()
            x_train, x_test, counts = feature_matrices(cfg, texts, raw_test)
            heads = new_heads(cfg).fit(x_train, labels)
            fit_seconds = time.perf_counter()-tick
            tick = time.perf_counter()
            test_probabilities = probabilities(heads, x_test)
            inference_seconds = time.perf_counter()-tick
        predicted = (test_probabilities >= .5).astype(np.int64)
        export = export_submission(args.output, raw_test, predicted)
        reopened = validate_submission(args.output, load_test(args.test)["Input Data"])
        if export != reopened:
            raise ValueError("Independent ZIP verification disagrees")
        if fingerprints != {"train": sha256(args.train), "test": sha256(args.test)}:
            raise ValueError("Source data changed during execution")
        if any(sha256(path) != digest for path, digest in protected.items()):
            raise ValueError("An existing study artifact changed during export")
        np.savez_compressed(args.log_dir / "test_predictions.npz", row_ids=np.arange(len(raw_test)),
                            predictions=predicted, probabilities=test_probabilities,
                            cultures=np.asarray(CULTURES), config_id=np.asarray(selection["selected_config"]))
        record.update({"status": "completed", "finished_at_utc": utc_now(), "fingerprints": fingerprints,
                       "training_rows": len(train), "feature_counts": counts,
                       "fit_seconds": fit_seconds, "inference_seconds": inference_seconds,
                       "optimizer_iterations": [head.n_iter_.tolist() for head in heads.estimators_],
                       "output": str(args.output), "validation": reopened,
                       "protected_study_files_unchanged": len(protected),
                       "elapsed_seconds": time.perf_counter()-start,
                       "competition_evidence": "ZIP generated and locally verified; not uploaded, hidden-test score pending"})
        print(json.dumps({"status": "completed", "config_id": selection["selected_config"],
                          "output": str(args.output), "validation": reopened}, indent=2))
    except Exception:
        record.update(status="failed", finished_at_utc=utc_now(), error=traceback.format_exc())
        raise
    finally:
        write_json(record_path, record)
        with (args.log_dir / "history.jsonl").open("a", encoding="utf-8") as history:
            history.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
