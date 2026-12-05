import numpy as np
import pytest

from toxicity.metrics import evaluate


@pytest.fixture
def balanced():
    return np.repeat([[0], [0], [1], [1]], 5, axis=1)


def test_all_correct_and_all_wrong(balanced):
    assert evaluate(balanced, balanced)["macro_f1"] == 1
    assert evaluate(balanced, 1 - balanced)["macro_f1"] == 0


@pytest.mark.parametrize("constant", [0, 1])
def test_constant_balanced(balanced, constant):
    scores = evaluate(balanced, np.full_like(balanced, constant))
    assert scores["macro_f1"] == pytest.approx(1 / 3)
    assert list(scores["per_culture"].values()) == pytest.approx([1 / 3] * 5)


@pytest.mark.parametrize("constant", [0, 1])
def test_absent_class_still_counts(constant):
    y = np.full((4, 5), constant, dtype=int)
    assert evaluate(y, y)["macro_f1"] == 0.5
    assert evaluate(y, 1 - y)["macro_f1"] == 0


def test_explicit_class_and_target_averaging(balanced):
    prediction = np.column_stack(
        [balanced[:, 0], 1 - balanced[:, 0], [0] * 4, [1] * 4, [0, 1, 1, 1]]
    )
    score = evaluate(balanced, prediction)
    assert list(score["per_culture"].values()) == pytest.approx(
        [1, 0, 1 / 3, 1 / 3, 11 / 15]
    )
    assert score["macro_f1"] == pytest.approx(0.48)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[0] * 4],
        [[0] * 6],
        [0] * 5,
        [[0] * 5, [0] * 4],
        [[2] * 5],
        [[True] * 5],
        [[0.0, 1.0, 0.0, 1.0, 0.0]],
        [["0"] * 5],
        [[0, 1, False, 0, 1]],
        [[None] * 5],
    ],
)
def test_invalid_metric_input(balanced, bad):
    with pytest.raises(ValueError):
        evaluate(balanced, bad)


def test_invalid_truth_rejected(balanced):
    with pytest.raises(ValueError):
        evaluate(np.full((4, 5), np.nan), balanced)
