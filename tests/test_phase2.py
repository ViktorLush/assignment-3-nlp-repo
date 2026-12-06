import numpy as np
import pytest
from scipy import sparse

from toxicity.models import make_model
from toxicity.phase2_core import (
    config,
    contraction_tokens,
    feature_matrices,
    grouped_folds,
    new_heads,
    paired_comparison,
    probabilities,
    select_one_se,
    validate_folds,
)
from toxicity.phase2_embeddings import validate_embeddings


def test_contractions_and_curly_apostrophes():
    assert contraction_tokens("you're don't won't I've") == [
        "you're",
        "don't",
        "won't",
        "I've",
    ]
    assert contraction_tokens("you’re don’t won’t I’ve") == contraction_tokens(
        "you're don't won't I've"
    )
    assert contraction_tokens("I a -- hello, world!") == ["hello", "world"]


def test_exact_original_feature_and_head_equivalence():
    texts = np.array(
        ["shared phrase gentle calm"] * 6 + ["shared phrase harsh anger"] * 6
    )
    y = np.repeat([[0] * 5, [1] * 5], 6, axis=0)
    original = make_model().fit(texts, y)
    xf, xv, dimensions = feature_matrices(config(), texts, texts)
    heads = new_heads(config()).fit(xf, y)
    np.testing.assert_array_equal(
        probabilities(heads, xv),
        np.column_stack([p[:, 1] for p in original.predict_proba(texts)]),
    )
    assert xf.shape[1] == dimensions["word"] + dimensions["char"]
    params = heads.estimator.get_params()
    # sklearn <=1.7 uses penalty='l2', l1_ratio=None; newer APIs encode L2 as
    # penalty='deprecated', l1_ratio=0. Neither representation is elastic net.
    assert (params["penalty"] == "l2" and params["l1_ratio"] in (None, 0)) or (
        params["penalty"] == "deprecated" and params["l1_ratio"] == 0
    )


def test_folds_reproducible_grouped_and_balanced():
    y = np.random.RandomState(9).randint(0, 2, (200, 5))
    groups = np.arange(len(y))
    groups[1] = groups[0]
    folds = grouped_folds(y, groups)
    np.testing.assert_array_equal(folds, grouped_folds(y, groups))
    validate_folds(y, groups, folds)
    assert folds[0] == folds[1]
    broken = folds.copy()
    broken[1] = (broken[0] + 1) % 5
    with pytest.raises(ValueError, match="Group crosses"):
        validate_folds(y, groups, broken)


def test_one_se_prefers_simpler_within_cutoff():
    rows = [
        {
            "config": config(C=c),
            "config_id": str(c),
            "mean_cv_f1": mean,
            "se_cv_f1": 0.01,
        }
        for c, mean in [(0.01, 0.5), (0.1, 0.68), (0.3, 0.695), (1.0, 0.7)]
    ]
    selected, details = select_one_se(rows)
    assert selected["config"]["C"] == 0.3
    assert details["cutoff"] == pytest.approx(0.69)
    simpler = {
        "config": config("word", C=1.0),
        "config_id": "word",
        "mean_cv_f1": 0.696,
        "se_cv_f1": 0.01,
    }
    assert select_one_se([*rows, simpler])[0]["config_id"] == "word"


@pytest.mark.parametrize("rep", ["word", "char", "word_char"])
def test_hybrid_preserves_lexical_block_and_stays_sparse(rep):
    texts = np.array(["a shared phrase for feature testing"] * 3)
    emb = np.ones((3, 4), dtype=np.float32) / 2
    lex, _, _ = feature_matrices(config(rep), texts, texts)
    hybrid, _, counts = feature_matrices(
        config(rep, kind="hybrid"), texts, texts, emb, emb
    )
    assert sparse.isspmatrix_csr(hybrid)
    np.testing.assert_allclose(hybrid[:, : lex.shape[1]].toarray(), lex.toarray())
    np.testing.assert_allclose(
        hybrid[:, lex.shape[1] :].toarray(), emb * np.sqrt(len(rep.split("_")))
    )
    assert counts["semantic"] == 4


def test_apostrophe_changes_only_word_branch():
    texts = np.array(["you're good and I've said don't"] * 3)
    original, _, counts = feature_matrices(config(), texts, texts)
    changed, _, new_counts = feature_matrices(
        config(tokenizer="apostrophe"), texts, texts
    )
    assert counts["char"] == new_counts["char"]
    np.testing.assert_array_equal(
        original[:, counts["word"] :].toarray(),
        changed[:, new_counts["word"] :].toarray(),
    )


def test_bootstrap_paired_identical_is_zero():
    y = np.repeat([[0] * 5, [1] * 5], 10, axis=0)
    folds = np.arange(20) % 5
    result = paired_comparison(y, y, y, np.arange(20), folds, repetitions=10)
    assert result["bootstrap"]["percentile_95_interval"] == [0, 0]
    assert result["label_transitions"]["both_correct"] == 100


def test_unregistered_search_parameters_rejected():
    with pytest.raises(ValueError):
        config(C=2.0)
    with pytest.raises(ValueError):
        config("char", tokenizer="apostrophe")
    with pytest.raises(ValueError):
        config(alpha=2.0)


def test_embedding_contract():
    valid = np.ones((3, 4), dtype=np.float32) / 2
    validate_embeddings(valid, 3, 4)
    for bad in [
        valid.astype(np.float64),
        valid * 2,
        np.full((3, 4), np.nan, dtype=np.float32),
        valid[:2],
    ]:
        with pytest.raises(ValueError):
            validate_embeddings(bad, 3, 4)
