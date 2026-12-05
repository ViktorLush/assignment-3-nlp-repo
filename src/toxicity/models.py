"""One fixed, untuned CPU text baseline; all feature fitting stays in Pipeline."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

MODEL_CONFIG = {
    "word": {
        "analyzer": "word",
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_df": 1.0,
        "max_features": 30000,
        "sublinear_tf": True,
        "lowercase": True,
        "strip_accents": None,
        "norm": "l2",
        "use_idf": True,
        "smooth_idf": True,
        "binary": False,
        "token_pattern": r"(?u)\b\w\w+\b",
    },
    "char": {
        "analyzer": "char_wb",
        "ngram_range": (3, 5),
        "min_df": 2,
        "max_df": 1.0,
        "max_features": 50000,
        "sublinear_tf": True,
        "lowercase": True,
        "strip_accents": None,
        "norm": "l2",
        "use_idf": True,
        "smooth_idf": True,
        "binary": False,
    },
    "logistic_regression": {
        "C": 1.0,
        "solver": "liblinear",
        "max_iter": 1000,
        "tol": 1e-4,
        "fit_intercept": True,
        "class_weight": None,
        "random_state": 42,
    },
    "threshold": 0.5,
    "description": "Independent binary LR outputs; concatenated word and character TF-IDF; no tuning",
}


def make_model() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(**MODEL_CONFIG["word"])),
                        ("char", TfidfVectorizer(**MODEL_CONFIG["char"])),
                    ],
                    n_jobs=1,
                ),
            ),
            (
                "classifier",
                MultiOutputClassifier(
                    LogisticRegression(**MODEL_CONFIG["logistic_regression"]), n_jobs=1
                ),
            ),
        ]
    )


def predict(model: Pipeline, texts):
    # Explicit >= 0.5 rule, matching the recorded threshold even for exact ties.
    import numpy as np

    probabilities = model.predict_proba(texts)
    return np.column_stack(
        [
            (prob[:, 1] >= MODEL_CONFIG["threshold"]).astype(np.int64)
            for prob in probabilities
        ]
    )


def probabilities(heads, matrix) -> np.ndarray:
    import numpy as np

    result = np.column_stack([p[:, 1] for p in heads.predict_proba(matrix)])
    check_probabilities(result, matrix.shape[0])
    return result


def check_probabilities(values, rows):
    values = np.asarray(values)
    if (
        values.shape != (rows, 5)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("Expected finite (rows,5) probabilities in [0,1]")
    return values
