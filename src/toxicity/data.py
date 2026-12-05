"""Strict data contracts. Text is preserved exactly as decoded from CSV."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

CULTURES = ("Ethiopia", "India", "Italy", "Nigeria", "Russia")
COLUMNS = ["Input Data", "Labels"]


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binary_matrix(
    values, *, name: str = "labels", rows: int | None = None
) -> np.ndarray:
    """Reject booleans, floats, ragged arrays, empty data and nonbinary values."""
    try:
        matrix = np.asarray(values, dtype=object)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a rectangular integer matrix") from exc
    if matrix.ndim != 2 or matrix.shape[1] != len(CULTURES) or len(matrix) == 0:
        raise ValueError(f"{name} must have nonempty shape (n, {len(CULTURES)})")
    if rows is not None and len(matrix) != rows:
        raise ValueError(f"{name}: expected {rows} rows, got {len(matrix)}")
    for value in matrix.flat:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(f"{name} must contain integers, excluding booleans")
        if value not in (0, 1):
            raise ValueError(f"{name} must contain only 0 and 1")
    return matrix.astype(np.int64)


def parse_labels(values) -> np.ndarray:
    parsed = []
    for row, value in enumerate(values):
        try:
            labels = json.loads(value)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"Invalid label JSON at row {row}") from exc
        if not isinstance(labels, list) or len(labels) != len(CULTURES):
            raise ValueError(f"Label row {row} must be a JSON list of five integers")
        if any(type(x) is not int or x not in (0, 1) for x in labels):
            raise ValueError(
                f"Label row {row} must contain binary integers, excluding booleans"
            )
        parsed.append(labels)
    return binary_matrix(parsed)


def read_frame(path_or_buffer) -> pd.DataFrame:
    # Validate row width explicitly: pandas may infer an index from excess CSV
    # fields or skip empty records. csv.reader also preserves CR/LF and NUL text.
    if hasattr(path_or_buffer, "read"):
        content = path_or_buffer.read()
    else:
        content = Path(path_or_buffer).read_bytes()
    if isinstance(content, bytes):
        content = content.decode("utf-8")
    reader = csv.reader(io.StringIO(content, newline=""), strict=True)
    if next(reader, None) != COLUMNS:
        raise ValueError(f"CSV columns must be exactly {COLUMNS}, in that order")
    rows = []
    try:
        for row in reader:
            if len(row) != len(COLUMNS):
                raise ValueError(
                    f"CSV record ending at line {reader.line_num} must have exactly two fields"
                )
            rows.append(row)
    except csv.Error as exc:
        raise ValueError("Malformed CSV syntax") from exc
    frame = pd.DataFrame(rows, columns=COLUMNS, dtype=str)
    if frame.empty or frame["Input Data"].map(lambda text: not text.strip()).any():
        raise ValueError("CSV must contain nonblank input texts")
    if frame["Input Data"].duplicated().any():
        raise ValueError("Duplicate input texts are not allowed")
    return frame


def load_train(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    frame = read_frame(path)
    return frame, parse_labels(frame["Labels"])


def load_test(path: str | Path) -> pd.DataFrame:
    frame = read_frame(path)
    if (frame["Labels"] != "").any():
        raise ValueError(
            "Test Labels must be blank; they must never be treated as zeros"
        )
    return frame
