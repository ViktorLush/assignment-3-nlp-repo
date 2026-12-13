"""Nested grouped cross-validation and the final test refit for E3-D."""

from pathlib import Path

import numpy as np

from .data import CULTURES, load_corpus
from .embeddings import prepare_embeddings
from .export import write_submission
from .model import Bundle, decide, e3d_scores, macro_f1, make_cache, predict_test, select_parameters


def cross_validate(bundle, cv_ids, cv_folds):
    oof_scores = np.full((len(cv_ids), 5), np.nan)
    fold_scores = []
    for fold in range(5):
        fit_ids = cv_ids[cv_folds != fold]
        positions = np.flatnonzero(cv_folds == fold)
        eval_ids = cv_ids[positions]
        params, _inner = select_parameters(bundle, fit_ids)
        scores = e3d_scores(bundle, make_cache(bundle, fit_ids, eval_ids), params)
        oof_scores[positions] = scores
        score, _per_culture = macro_f1(bundle.labels[eval_ids], decide(scores))
        fold_scores.append(score)
        print(f"E3-D fold {fold}: macro-F1 {score:.4f} params {params}", flush=True)
    if not np.isfinite(oof_scores).all():
        raise ValueError("An outer row was left without a score")
    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores, ddof=1))
    pooled_score, pooled_cultures = macro_f1(bundle.labels[cv_ids], decide(oof_scores))
    frozen, frozen_score = select_parameters(bundle, cv_ids)
    print(f"mean macro-F1 {mean_score:.4f}")
    print(f"std {std_score:.4f}")
    print(f"pooled macro-F1 {pooled_score:.4f}")
    for culture, score in pooled_cultures.items():
        print(f"{culture} {score:.4f}")
    print("frozen parameters", frozen)
    print(f"inner macro-F1 on the 799 fitting rows {frozen_score:.4f}")
    return dict(
        mean_macro_f1=mean_score,
        std_macro_f1=std_score,
        pooled_macro_f1=pooled_score,
        per_culture=pooled_cultures,
        frozen=frozen,
        frozen_inner_macro_f1=frozen_score,
    )


def run(root):
    """Load data, prepare embeddings, select E3-D, and write submission.csv."""
    root = Path(root)
    corpus = load_corpus(root)
    train_embeddings, test_embeddings, source = prepare_embeddings(
        root, corpus.texts, corpus.test_texts
    )
    print("root", root)
    print("train", len(corpus.texts), "test", len(corpus.test_texts), "cv", len(corpus.cv_ids))
    print("embeddings", source, train_embeddings.shape)
    bundle = Bundle(
        texts=corpus.texts,
        labels=corpus.labels,
        embeddings=train_embeddings,
        group_ids=corpus.group_ids,
    )
    summary = cross_validate(bundle, corpus.cv_ids, corpus.cv_folds)
    predictions = predict_test(bundle, corpus.test_texts, test_embeddings, summary["frozen"])
    destination = write_submission(root / "submission.csv", corpus.test_texts, predictions)
    print("wrote", destination)
    print("rows", len(corpus.test_texts))
    print("positive counts", dict(zip(CULTURES, predictions.sum(axis=0).tolist())))
    summary["submission"] = str(destination)
    summary["embedding_source"] = source
    return summary
