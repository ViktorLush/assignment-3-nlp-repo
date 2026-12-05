"""Submission orchestration: frozen choice, valid export, cache and failures."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from toxicity.data import sha256
from toxicity.preservation import verify_files
from toxicity.submission import make_submission
from toxicity.utils import read_json, write_json


@pytest.fixture
def project(tmp_path, monkeypatch):
    import toxicity.submission as submission

    train = tmp_path / "data/public_data/train.csv"
    test = tmp_path / "data/test.csv"
    train.parent.mkdir(parents=True)
    texts = [f'text {i}, "quoted"\nsecond line' for i in range(1000)]
    labels = [[(i + j) % 2 for j in range(5)] for i in range(1000)]
    pd.DataFrame(
        {"Input Data": texts, "Labels": [json.dumps(y) for y in labels]}
    ).to_csv(train, index=False)
    pd.DataFrame({"Input Data": texts, "Labels": [""] * 1000}).to_csv(test, index=False)
    write_json(
        tmp_path / "artifacts/phase1/data_audit.json",
        {"fingerprints": {"train": sha256(train), "test": sha256(test)}},
    )
    result = {
        "config_id": "qwen-hybrid-C0.3-a1",
        "config": {"kind": "hybrid", "C": 0.3, "alpha": 1.0},
        "mean_cv_f1": 0.7,
        "std_cv_f1": 0.02,
    }
    monkeypatch.setattr(submission, "select_model", lambda root, model: result)
    return tmp_path, np.array(labels), texts


def test_submission_freezes_selection_and_reuses_verified_output(project, monkeypatch):
    import toxicity.submission as submission

    root, labels, texts = project
    calls = []

    def predict(root, result, train_texts, y, test_texts):
        assert (root / "artifacts/submissions/best/selection.json").exists()
        assert np.array_equal(y, labels) and list(test_texts) == texts
        calls.append(True)
        return labels * 0.8 + 0.1, {"device": "synthetic unit test"}

    monkeypatch.setattr(submission, "predict_selected", predict)
    first = make_submission(root)
    assert first["verification"]["rows"] == 1000
    assert first["verification"]["exact_text_sequence"]
    assert first["upload_status"] == "not uploaded"
    second = make_submission(root)
    assert len(calls) == 1 and first == second


def test_submission_rejects_nan_without_dummy_predictions(project, monkeypatch):
    import toxicity.submission as submission

    root, _, _ = project
    monkeypatch.setattr(
        submission, "predict_selected", lambda *a: (np.full((1000, 5), np.nan), {})
    )
    with pytest.raises(ValueError, match="finite"):
        make_submission(root)
    assert not (root / "artifacts/submission_best.zip").exists()
    assert read_json(root / "artifacts/submissions/best/run.json")["status"] == "failed"


def test_submission_protects_historical_zip(project):
    root, _, _ = project
    with pytest.raises(ValueError, match="Historical"):
        make_submission(root, output=root / "artifacts/submission.zip")


def test_preservation_checks_original_and_refactored_source(tmp_path):
    source = tmp_path / "src/module.py"
    source.parent.mkdir()
    source.write_text("original source\n")
    original_hash = sha256(source)
    archive = tmp_path / "artifacts/archive/source.zip"
    archive.parent.mkdir(parents=True)
    with ZipFile(archive, "w") as z:
        z.write(source, "src/module.py")
    source.write_text("refactored source\n")
    write_json(
        tmp_path / "artifacts/cleanup/manifest.json",
        {
            "archive": "artifacts/archive/source.zip",
            "source_map": {
                "src/module.py": {
                    "new_path": "src/module.py",
                    "new_sha256": sha256(source),
                }
            },
        },
    )
    result = verify_files(tmp_path, {"src/module.py": original_hash})
    assert result["verified"] and result["archived_before_refactor"] == 1
    source.write_text("unexpected edit\n")
    with pytest.raises(ValueError, match="changed after verification"):
        verify_files(tmp_path, {"src/module.py": original_hash})
