"""Write the competition CSV and read it back."""

import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import COLUMNS, CULTURES, parse_labels, read_frame


def write_submission(path, texts, predictions):
    texts = list(texts)
    predictions = np.asarray(predictions)
    if predictions.shape != (len(texts), len(CULTURES)):
        raise ValueError("Test predictions must have one row per test text and five cultures")
    frame = pd.DataFrame(
        {
            COLUMNS[0]: texts,
            COLUMNS[1]: [json.dumps(row.tolist(), separators=(",", ":")) for row in predictions],
        }
    )
    destination = Path(path)
    buffer = io.StringIO(newline="")
    frame.to_csv(buffer, index=False, lineterminator="\n", quoting=csv.QUOTE_ALL)
    destination.write_text(buffer.getvalue(), encoding="utf-8")
    checked = read_frame(destination)
    if checked["Input Data"].tolist() != texts:
        raise ValueError("submission.csv does not preserve the test texts in order")
    if not np.array_equal(parse_labels(checked["Labels"]), predictions):
        raise ValueError("submission.csv labels do not match the test predictions")
    return destination
