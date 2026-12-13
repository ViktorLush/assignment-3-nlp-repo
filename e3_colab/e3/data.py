"""Training table, test table, and the frozen grouped split."""

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CULTURES = ("Ethiopia", "India", "Italy", "Nigeria", "Russia")
COLUMNS = ["Input Data", "Labels"]
SEED = 42


def binary_matrix(values, name="labels", rows=None):
    matrix = np.asarray(values, dtype=object)
    if matrix.ndim != 2 or matrix.shape[1] != len(CULTURES) or len(matrix) == 0:
        raise ValueError(f"{name} must have nonempty shape (n, {len(CULTURES)})")
    if rows is not None and len(matrix) != rows:
        raise ValueError(f"{name}: expected {rows} rows, got {len(matrix)}")
    for value in matrix.flat:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must contain integers, excluding booleans")
        if int(value) not in (0, 1):
            raise ValueError(f"{name} must contain only 0 and 1")
    return matrix.astype(np.int64)


def parse_labels(values):
    parsed = []
    for row, value in enumerate(values):
        try:
            labels = json.loads(value)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"Invalid label JSON at row {row}") from exc
        if not isinstance(labels, list) or len(labels) != len(CULTURES):
            raise ValueError(f"Label row {row} must be a JSON list of five integers")
        if any(type(item) is not int or item not in (0, 1) for item in labels):
            raise ValueError(f"Label row {row} must contain binary integers, excluding booleans")
        parsed.append(labels)
    return binary_matrix(parsed)


def read_frame(path_or_buffer):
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
        for record in reader:
            if len(record) != len(COLUMNS):
                raise ValueError(
                    f"CSV record ending at line {reader.line_num} must have exactly two fields"
                )
            rows.append(record)
    except csv.Error as exc:
        raise ValueError("Malformed CSV syntax") from exc
    frame = pd.DataFrame(rows, columns=COLUMNS, dtype=str)
    if frame.empty or frame["Input Data"].map(lambda text: not text.strip()).any():
        raise ValueError("CSV must contain nonblank input texts")
    if frame["Input Data"].duplicated().any():
        raise ValueError("Duplicate input texts are not allowed")
    return frame


@dataclass(frozen=True)
class Corpus:
    texts: np.ndarray
    labels: np.ndarray
    test_texts: np.ndarray
    group_ids: np.ndarray
    cv_ids: np.ndarray
    cv_folds: np.ndarray


def load_corpus(root):
    root = Path(root)
    train = read_frame(root / "data" / "train.csv")
    labels = parse_labels(train["Labels"])
    test = read_frame(root / "data" / "test.csv")
    if (test["Labels"] != "").any():
        raise ValueError("Test Labels must be blank; they must never be treated as zeros")
    split = np.load(root / "cache" / "frozen_split.npz")
    group_ids = split["group_ids"].astype(np.int64)
    cv_ids = split["row_ids"].astype(np.int64)
    cv_folds = split["fold_ids"].astype(np.int64)
    texts = train["Input Data"].to_numpy()
    if group_ids.shape != (len(texts),):
        raise ValueError("Frozen group ids do not match the training table")
    if not np.array_equal(split["y_true"].astype(np.int64), labels[cv_ids]):
        raise ValueError("Frozen CV labels do not match the training table")
    if not np.array_equal(split["cv_group_ids"].astype(np.int64), group_ids[cv_ids]):
        raise ValueError("Frozen CV groups do not match the near-duplicate groups")
    if set(cv_folds.tolist()) != set(range(5)):
        raise ValueError("The frozen split must contain folds 0 through 4")
    return Corpus(
        texts=texts,
        labels=labels,
        test_texts=test["Input Data"].to_numpy(),
        group_ids=group_ids,
        cv_ids=cv_ids,
        cv_folds=cv_folds,
    )
