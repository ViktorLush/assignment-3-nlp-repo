"""Assignment metric: average binary class-macro F1 equally across cultures."""

import numpy as np
from sklearn.metrics import f1_score

from .data import CULTURES, binary_matrix


def evaluate(y_true, y_pred) -> dict:
    truth = binary_matrix(y_true, name="y_true")
    predicted = binary_matrix(y_pred, name="y_pred", rows=len(truth))
    scores = [
        float(
            f1_score(
                truth[:, i],
                predicted[:, i],
                labels=[0, 1],
                average="macro",
                zero_division=0,
            )
        )
        for i in range(len(CULTURES))
    ]
    return {
        "macro_f1": float(np.mean(scores)),
        "per_culture": dict(zip(CULTURES, scores)),
    }
