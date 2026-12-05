import numpy as np
import pytest

from toxicity.exploration import duplicate_groups
from toxicity.models import make_model, predict
from toxicity.validation import make_split, validate_split


def test_duplicate_normalization_and_grouping():
    groups, report = duplicate_groups(
        [
            "Alpha beta gamma delta epsilon",
            "  ALPHA  beta gamma delta epsilon  ",
            "Completely unrelated sentence with different vocabulary",
        ]
    )
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]
    assert report["normalized_exact_pairs"] == 1
    assert report["group_count"] == 2


def test_reproducible_group_holdout():
    rng = np.random.RandomState(3)
    y = rng.randint(0, 2, (200, 5))
    groups = np.arange(len(y))
    groups[1] = groups[0]
    groups[53] = groups[52]
    fit, val = make_split(y, groups)
    repeated = make_split(y, groups)
    np.testing.assert_array_equal(fit, repeated[0])
    np.testing.assert_array_equal(val, repeated[1])
    validate_split(y, groups, fit, val)
    assert len(set(groups[fit]) & set(groups[val])) == 0
    assert abs(len(val) / len(y) - 0.2) < 0.03


def test_crossing_group_rejected():
    y = np.repeat([[0] * 5, [1] * 5], 5, axis=0)
    groups = np.zeros(10, dtype=int)
    with pytest.raises(ValueError, match="groups cross"):
        validate_split(y, groups, np.arange(0, 10, 2), np.arange(1, 10, 2))


def test_model_vocabulary_fitted_only_on_fitting_texts():
    texts = np.array(
        ["shared phrase gentle calm"] * 6 + ["shared phrase harsh anger"] * 6
    )
    labels = np.repeat([[0] * 5, [1] * 5], 6, axis=0)
    model = make_model().fit(texts, labels)
    vocab_before = {
        name: dict(v.vocabulary_)
        for name, v in model.named_steps["features"].transformer_list
    }
    idf_before = {
        name: v.idf_.copy()
        for name, v in model.named_steps["features"].transformer_list
    }
    prediction = predict(model, ["validationonlytoken unseen zzzzz"] * 3)
    assert prediction.shape == (3, 5)
    assert set(np.unique(prediction)) <= {0, 1}
    for name, vectorizer in model.named_steps["features"].transformer_list:
        assert vectorizer.vocabulary_ == vocab_before[name]
        np.testing.assert_array_equal(vectorizer.idf_, idf_before[name])
        assert "validationonlytoken" not in vectorizer.vocabulary_
