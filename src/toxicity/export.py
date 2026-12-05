"""Lossless competition export, verified before replacing the output archive."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

from .data import COLUMNS, binary_matrix, parse_labels, read_frame, sha256


def validate_submission(
    path: str | Path, raw_texts, *, expected_rows: int = 1000
) -> dict:
    expected = list(raw_texts)
    if len(expected) != expected_rows or len(set(expected)) != len(expected):
        raise ValueError("Expected test sequence has wrong length or duplicate texts")
    with ZipFile(path) as archive:
        members = archive.infolist()
        if (
            len(members) != 1
            or members[0].is_dir()
            or members[0].filename != "submission.csv"
        ):
            raise ValueError(
                "Archive must contain exactly one flat member: submission.csv"
            )
        with archive.open(members[0]) as stream:
            frame = read_frame(stream)
    if len(frame) != expected_rows or frame["Input Data"].tolist() != expected:
        raise ValueError(
            "Submission must preserve the complete test text sequence exactly"
        )
    labels = parse_labels(frame["Labels"])
    return {
        "member": "submission.csv",
        "rows": len(frame),
        "shape": list(labels.shape),
        "exact_text_sequence": True,
        "sha256": sha256(path),
    }


def export_submission(
    path: str | Path, raw_texts, predictions, *, expected_rows: int = 1000
) -> dict:
    texts = list(raw_texts)
    labels = binary_matrix(predictions, name="predictions", rows=len(texts))
    if len(texts) != expected_rows or len(set(texts)) != len(texts):
        raise ValueError("Test texts must be unique and have the expected row count")
    frame = pd.DataFrame(
        {
            COLUMNS[0]: texts,
            COLUMNS[1]: [
                json.dumps(row.tolist(), separators=(",", ":")) for row in labels
            ],
        }
    )
    buffer = io.StringIO(newline="")
    frame.to_csv(buffer, index=False, lineterminator="\n", quoting=csv.QUOTE_ALL)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".pending.zip")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            member = ZipInfo("submission.csv", date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            archive.writestr(member, buffer.getvalue().encode("utf-8"))
        result = validate_submission(temporary, texts, expected_rows=expected_rows)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return result
