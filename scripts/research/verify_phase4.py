"""Local contracts, saved-evidence checks and tests only; never run corpus models."""

import argparse
import ast
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from toxicity.data import load_test, load_train, sha256
from toxicity.export import validate_submission
from toxicity.metrics import evaluate
from toxicity.phase4.analysis import bundle, comparison_table
from toxicity.phase4.configuration import contract, digest
from toxicity.phase4.protocol import REFERENCES, registered_manifest
from toxicity.phase4.study import aligned_predictions
from toxicity.preservation import verify_files
from toxicity.utils import read_json, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path(
            os.environ.get("PHASE4_TRAIN_PATH", ROOT / "data/public_data/train.csv")
        ),
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path(os.environ.get("PHASE4_TEST_PATH", ROOT / "data/test.csv")),
    )
    args = parser.parse_args()
    audit_root = ROOT / "artifacts/phase4/reliability_audit"
    output = ROOT / contract(ROOT)[0]["evidence_dir"]
    manifest = registered_manifest(ROOT)
    train, labels = load_train(args.train_path)
    test = load_test(args.test_path)
    assert sha256(args.train_path) == manifest["train_sha256"]
    assert sha256(args.test_path) == manifest["test_sha256"]
    assert len(train) == len(test) == 1000 and not set(train["Input Data"]) & set(
        test["Input Data"]
    )
    with np.load(ROOT / "artifacts/phase3/cv_splits.npz") as z:
        ids, folds, groups, y = [
            z[k].copy() for k in ("row_ids", "fold_ids", "group_ids", "y_true")
        ]
    assert np.array_equal(y, labels[ids])
    references = {}
    summary = []
    for name, (phase, identifier) in REFERENCES.items():
        record = read_json(ROOT / f"artifacts/{phase}/configurations/{identifier}.json")
        predicted = aligned_predictions(
            ROOT / f"artifacts/{phase}/predictions/{identifier}.npz",
            ids,
            folds,
            groups,
            y,
        )
        mean = float(
            np.mean(
                [
                    evaluate(y[folds == f], predicted[folds == f])["macro_f1"]
                    for f in range(5)
                ]
            )
        )
        assert np.isclose(mean, record["mean_cv_f1"], rtol=0, atol=1e-12)
        references[name] = dict(
            config_id=identifier,
            mean_cv_f1=mean,
            source=f"artifacts/{phase}/configurations/{identifier}.json",
        )
        summary.append(
            dict(
                method="prior:" + name,
                config_id=identifier,
                status="historical completed reference",
                mean_cv_f1=mean,
                std_cv_f1=record["std_cv_f1"],
                runtime_seconds=record["runtime_seconds"],
                **{
                    c: float(
                        np.mean(
                            [f["validation"]["per_culture"][c] for f in record["folds"]]
                        )
                    )
                    for c in manifest["cultures"]
                },
            )
        )
    summary.extend(
        dict(method=c["method"], config_id=c["id"], status="not_executed")
        for c in manifest["candidates"]
    )
    pd.DataFrame(summary).to_csv(output / "all_runs_summary.csv", index=False)
    (output / "comparison_report.md").write_text(
        "# Phase4 implementation handoff\n\nNo new Phase4 experiment has executed. Blank scores mean unavailable, not zero. Historical references below were verified against saved aligned OOF; no model was rerun.\n\n"
        + comparison_table(summary)
        + "\n\nSee docs/phase4.md and local_verification.json. A real Kaggle run will generate detailed diagnostics and replace this pending overview in its own output directory.\n"
    )
    (output / "GROK_HANDOFF.md").write_text(
        "# Phase4 handoff before GPU execution\n\nStatus: implemented and locally tested with mocks/synthetic data; full evaluation not executed.\n"
        "- Run instructions and scientific decisions: docs/phase4.md.\n"
        "- Main notebook: notebooks/phase4_research_kaggle.ipynb.\n"
        "- Fixed candidates/prompts/checkpoints/selection/failure policy: configs/phase4.json -> immutable registered manifest and experiment_manifest.json.\n"
        "- Source checks: source_review.json; local test/preservation evidence: local_verification.json and local_tests.log.\n"
        "- Existing reference replay and15 unexecuted candidates: all_runs_summary.csv and comparison_report.md.\n"
        "After Kaggle returns, inspect each method's configurations/, folds/, diagnostics/, OOF files, errors, generated representations and retrieved_neighbors.jsonl. Actual output paths and independent-analysis questions are generated by toxicity.phase4.analysis.report.\n"
        "No model or method improvement, GPU reliability, new submission score or independent review is claimed. No external analyst was contacted.\n"
    )
    notebook = nbformat.read(
        ROOT / "notebooks/phase4_research_kaggle.ipynb", as_version=4
    )
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert cell.execution_count is None and not cell.outputs
    # Finder rewrites .DS_Store independently of experiments. Record discrepancies
    # explicitly, while keeping scientific inputs/results under strict validation.
    filesystem_metadata = {}

    def verify_scientific_files(expected_files, scope):
        protected = dict(expected_files)
        for path in list(protected):
            if Path(path).name == ".DS_Store":
                expected = protected.pop(path)
                actual = sha256(ROOT / path) if (ROOT / path).is_file() else None
                filesystem_metadata[f"{scope}:{path}"] = dict(
                    expected_sha256=expected,
                    actual_sha256=actual,
                    unchanged=actual == expected,
                    scope="Finder metadata; excluded from scientific preservation checks",
                )
        return verify_files(ROOT, protected)

    preservation = verify_scientific_files(
        read_json(ROOT / "artifacts/cleanup/manifest.json")["protected_results"],
        "cleanup",
    )
    historical = {
        p: verify_scientific_files(
            read_json(ROOT / f"artifacts/{p}/preservation_hashes.json"), p
        )
        for p in ("phase3",)
    }
    historical["phase2"] = verify_scientific_files(
        read_json(ROOT / "artifacts/phase2/experiment_manifest.json")[
            "preserved_files"
        ],
        "phase2",
    )
    archives = {
        name: validate_submission(
            ROOT / f"artifacts/{name}", test["Input Data"].tolist()
        )
        for name in ("submission.zip", "submission_final.zip", "submission_best.zip")
    }
    audit_expected = read_json(audit_root / "preservation_hashes.json")
    archived_metadata = []
    for path, expected in audit_expected.items():
        if (ROOT / path).is_file() and sha256(ROOT / path) == expected:
            continue
        if path != "artifacts/cleanup/manifest.json":
            raise ValueError(f"Pre-audit scientific evidence changed: {path}")
        with ZipFile(
            ROOT / "artifacts/archive/phase4_before_reliability.zip"
        ) as archive:
            import hashlib

            assert hashlib.sha256(archive.read(path)).hexdigest() == expected
        archived_metadata.append(path)
    audit_preservation = dict(
        files_checked=len(audit_expected),
        unchanged_in_place=len(audit_expected) - len(archived_metadata),
        authorized_metadata_archived=archived_metadata,
    )
    with (output / "local_tests.log").open("w") as log:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ,
                PHASE4_TRAIN_PATH=str(args.train_path),
                PHASE4_TEST_PATH=str(args.test_path),
            ),
        )
    text = (output / "local_tests.log").read_text()
    record = dict(
        verified_at_utc=utc_now(),
        python=sys.version,
        platform=platform.platform(),
        command=f"{sys.executable} -m pytest -q",
        tests_exit_code=result.returncode,
        manifest_path=contract(ROOT)[0]["manifest_path"],
        manifest_sha256=digest(ROOT / contract(ROOT)[0]["manifest_path"]),
        tests_summary=text.strip().splitlines()[-1],
        implemented_configurations=len(manifest["candidates"]),
        notebook_code_cells=sum(c.cell_type == "code" for c in notebook.cells),
        notebook_status="nbformat/schema, AST and mock stage orchestration tested; real Kaggle Run all pending",
        measured_reference_replay=references,
        preservation=preservation,
        filesystem_metadata=filesystem_metadata,
        historical_preservation=historical,
        pre_audit_preservation=audit_preservation,
        existing_submissions=archives,
        actual_local_work="Tests with synthetic/mock inference and saved-reference contract checks. No full embeddings, new corpus inference, new CV fitting, neural training or official test inference.",
        pending=[
            "Pinned managed Python3.12.13 Linux/CUDA clean install",
            "Real CUDA smoke",
            "Full Phase4 evaluation",
            "New candidate exports and competition scores",
        ],
        phase4_experiment_results=None,
        local_package_versions={
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "torch",
                "transformers",
                "kernels",
                "huggingface-hub",
                "pytest",
                "nbformat",
            )
        },
    )
    write_json(output / "local_verification.json", record)
    if result.returncode:
        print(text)
        raise SystemExit(result.returncode)
    archive = bundle(output)
    print(record["tests_summary"])
    print(
        f"Prior evidence preserved; Phase4 full experiments not executed. Bundle: {archive}"
    )


if __name__ == "__main__":
    main()
