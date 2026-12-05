"""Small train-only EDA. Near-duplicate outputs contain indices, never raw texts."""

import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import CULTURES, binary_matrix

NEAR_DUPLICATE_CONFIG = {
    "normalization": "NFKC, casefold, collapse whitespace (EDA/grouping only)",
    "analyzer": "char",
    "ngram_range": [5, 5],
    "cosine_threshold": 0.80,
    "rationale": "Conservatively keep high lexical-overlap pairs together before model fitting; not semantic deduplication",
}


def length_summary(texts) -> dict:
    def summary(values):
        return {
            "min": int(np.min(values)),
            "median": float(np.median(values)),
            "max": int(np.max(values)),
            "mean": float(np.mean(values)),
            "p05": float(np.quantile(values, 0.05)),
            "p95": float(np.quantile(values, 0.95)),
        }

    return {
        "characters": summary([len(text) for text in texts]),
        "whitespace_words": summary([len(text.split()) for text in texts]),
    }


def normalize_for_duplicates(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def duplicate_groups(texts) -> tuple[np.ndarray, dict]:
    """Connected components for normalized equality or char-5 TF-IDF cosine >= .8.

    This exploratory vectorizer sees train texts only and is never reused as model
    features. Quadratic pair search is appropriate for the supplied 1,000 rows.
    The threshold is chosen without labels or validation performance.
    """
    texts = list(texts)
    normalized = [normalize_for_duplicates(text) for text in texts]
    features = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), lowercase=False)
    try:
        matrix = features.fit_transform(normalized)
    except ValueError as exc:
        raise ValueError(
            "Near-duplicate scan needs nonempty character 5-grams"
        ) from exc
    similarities = (matrix @ matrix.T).toarray()
    parent = list(range(len(texts)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    pairs = []
    normalized_exact = 0
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            exact = normalized[i] == normalized[j]
            normalized_exact += int(exact)
            if exact or similarities[i, j] >= NEAR_DUPLICATE_CONFIG["cosine_threshold"]:
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
                pairs.append(
                    {
                        "row_a": i,
                        "row_b": j,
                        "cosine": float(similarities[i, j]),
                        "normalized_exact": exact,
                    }
                )
    groups = np.array([root(i) for i in range(len(texts))], dtype=np.int64)
    sizes = Counter(groups.tolist())
    counts = {
        str(t): int((np.triu(similarities, k=1) >= t).sum())
        for t in (0.70, 0.80, 0.85, 0.90, 0.95)
    }
    return groups, {
        "config": NEAR_DUPLICATE_CONFIG,
        "pairs": pairs,
        "normalized_exact_pairs": normalized_exact,
        "pairs_by_threshold": counts,
        "group_count": len(sizes),
        "non_singleton_groups": {str(g): n for g, n in sizes.items() if n > 1},
        "limitation": "Lexical similarity only; may miss paraphrases or group similar templates with different meanings",
    }


def train_eda(texts, labels, near_duplicates: dict) -> dict:
    y = binary_matrix(labels)
    combinations = Counter("".join(map(str, row)) for row in y.tolist())
    positives = y.sum(axis=1)
    return {
        "rows": len(y),
        "cultures": CULTURES,
        "label_shape": list(y.shape),
        "positive_counts": dict(zip(CULTURES, y.sum(axis=0).tolist())),
        "negative_counts": dict(zip(CULTURES, (1 - y).sum(axis=0).tolist())),
        "label_combinations": dict(sorted(combinations.items())),
        "combination_count": len(combinations),
        "rarest_combination_count": min(combinations.values()),
        "positive_labels_per_text": np.bincount(positives, minlength=6).tolist(),
        "all_labels_agree": int(((positives == 0) | (positives == 5)).sum()),
        "labels_disagree": int(((positives > 0) & (positives < 5)).sum()),
        "lengths": length_summary(texts),
        "positive_cooccurrence_counts": (y.T @ y).tolist(),
        "pearson_label_correlations": np.corrcoef(y.T).tolist(),
        "positive_prevalence_by_character_quartile": [
            {
                "quartile": q + 1,
                "rows": len(indices),
                "positive_rates": y[indices].mean(axis=0).tolist(),
            }
            for q, indices in enumerate(
                np.array_split(np.argsort([len(t) for t in texts], kind="stable"), 4)
            )
        ],
        "near_duplicates": near_duplicates,
        "interpretation": "These summarize dataset annotations; they are not national population estimates.",
    }


def plot_eda(texts, eda: dict, path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for axis, values, title, xlabel in [
        (axes[0, 0], [len(t) for t in texts], "Train text length", "Characters"),
        (
            axes[0, 1],
            [len(t.split()) for t in texts],
            "Train text length",
            "Whitespace-separated words",
        ),
    ]:
        axis.hist(values, bins=25, color="#326b9e", edgecolor="white")
        axis.set(title=title, xlabel=xlabel, ylabel="Texts")
    for axis, key, title, fmt, limits in [
        (
            axes[1, 0],
            "positive_cooccurrence_counts",
            "Train positive-label co-occurrence",
            ".0f",
            (0, len(texts)),
        ),
        (
            axes[1, 1],
            "pearson_label_correlations",
            "Train annotation correlation",
            ".3f",
            (0, 1),
        ),
    ]:
        matrix = np.asarray(eda[key])
        im = axis.imshow(matrix, cmap="Blues", vmin=limits[0], vmax=limits[1])
        axis.set_xticks(range(len(CULTURES)), CULTURES, rotation=35, ha="right")
        axis.set_yticks(range(len(CULTURES)), CULTURES)
        axis.set_title(title)
        for i in range(len(CULTURES)):
            for j in range(len(CULTURES)):
                axis.text(
                    j,
                    i,
                    format(matrix[i, j], fmt),
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > sum(limits) / 2 else "#172b4d",
                )
        fig.colorbar(im, ax=axis, shrink=0.8)
    fig.suptitle("Training data only: five majority-vote annotation targets")
    fig.savefig(path, dpi=150)
    plt.close(fig)
