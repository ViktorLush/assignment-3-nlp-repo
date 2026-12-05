import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from toxicity.data import COLUMNS, load_test, load_train, parse_labels, read_frame
from toxicity.export import export_submission, validate_submission


@pytest.mark.parametrize(
    "value",
    [
        "",
        "None",
        "[0,0,0,0]",
        "[0,0,0,0,0,1]",
        "[0,0,0,0,2]",
        "[0,0,0,0,true]",
        "[0,0,0,0,0.0]",
        '[0,0,0,0,"0"]',
        '{"x":[0,0,0,0,0]}',
        '"00000"',
        "[null,0,0,0,0]",
        "__import__('os').system('false')",
    ],
)
def test_invalid_json_contract(value):
    with pytest.raises(ValueError):
        parse_labels([value])


def test_strict_columns_and_blank_text():
    for data in [
        "Labels,Input Data\n,x\n",
        "Input Data,Labels,extra\nx,,\n",
        "Input Data,Labels\n   ,\n",
        "Input Data,Labels\nx,\nx,\n",
        "Input Data,Labels\nextra,text,\n",
        "Input Data,Labels\ntext\n",
        "Input Data,Labels\ntext,\n\n",
        'Input Data,Labels\n"unclosed,\n',
    ]:
        with pytest.raises(ValueError):
            read_frame(io.StringIO(data))


def test_test_labels_remain_blank(tmp_path):
    path = tmp_path / "test.csv"
    pd.DataFrame({"Input Data": ["NA", "null"], "Labels": ["", ""]}).to_csv(
        path, index=False
    )
    assert load_test(path)["Input Data"].tolist() == ["NA", "null"]
    with pytest.raises(ValueError):
        load_train(path)
    pd.DataFrame({"Input Data": ["NA"], "Labels": ["[0,0,0,0,0]"]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError):
        load_test(path)


def test_export_lossless_round_trip(tmp_path):
    texts = [
        "comma, text",
        'a "quote"',
        "line one\nline two",
        "CR\ronly",
        "CRLF\r\nline",
        "  café Привет  ",
        "NA",
        "null",
        "NUL\x00character",
    ]
    prediction = np.array([[0, 1, 0, 0, 1]] * len(texts), dtype=np.int64)
    path = tmp_path / "submission.zip"
    report = export_submission(path, texts, prediction, expected_rows=len(texts))
    assert report["exact_text_sequence"]
    assert report == validate_submission(path, texts, expected_rows=len(texts))
    with ZipFile(path) as archive:
        assert archive.namelist() == ["submission.csv"]
        frame = read_frame(archive.open("submission.csv"))
    assert frame["Input Data"].tolist() == texts
    np.testing.assert_array_equal(parse_labels(frame["Labels"]), prediction)


@pytest.mark.parametrize(
    "bad", [[[0] * 5], [[True] * 5] * 2, [[0.0] * 5] * 2, [[0] * 4] * 2, [[2] * 5] * 2]
)
def test_export_rejects_bad_predictions(tmp_path, bad):
    with pytest.raises(ValueError):
        export_submission(tmp_path / "bad.zip", ["a", "b"], bad, expected_rows=2)
    assert not (tmp_path / "bad.zip").exists()


@pytest.mark.parametrize(
    "corruption",
    [
        "extra_file",
        "directory",
        "reordered",
        "changed",
        "duplicate",
        "bool_label",
        "wrong_columns",
        "missing_row",
    ],
)
def test_archive_tampering_is_rejected(tmp_path, corruption):
    path = tmp_path / "tampered.zip"
    texts = ["first text", "second text"]
    frame = pd.DataFrame({COLUMNS[0]: texts, COLUMNS[1]: [json.dumps([0] * 5)] * 2})
    if corruption == "reordered":
        frame = frame.iloc[::-1]
    if corruption == "changed":
        frame.loc[0, COLUMNS[0]] += " "
    if corruption == "duplicate":
        frame.loc[1, COLUMNS[0]] = texts[0]
    if corruption == "bool_label":
        frame.loc[0, COLUMNS[1]] = "[true,0,0,0,0]"
    if corruption == "wrong_columns":
        frame = frame[COLUMNS[::-1]]
    if corruption == "missing_row":
        frame = frame.iloc[:1]
    with ZipFile(path, "w") as archive:
        archive.writestr("submission.csv", frame.to_csv(index=False))
        if corruption == "extra_file":
            archive.writestr("extra.txt", "unexpected")
        if corruption == "directory":
            archive.writestr("folder/", "")
    with pytest.raises(ValueError):
        validate_submission(path, texts, expected_rows=2)
