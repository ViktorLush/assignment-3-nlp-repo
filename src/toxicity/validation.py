"""Frozen group-aware multilabel holdout, selected before evaluating any model."""

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from .data import CULTURES, binary_matrix

SPLIT_CONFIG = {
    "name": "group_iterative_holdout_seed42",
    "seed": 42,
    "validation_fraction_of_groups": 0.20,
    "method": "Iterative multilabel stratification of group-level presence of both class values",
    "rationale": "Keep lexical near-duplicates together; preserve marginal class balance rather than stratifying 32 rare combinations",
    "estimate": "Holdout comparison/selection score; not an independent estimate after method selection",
    "future_tuning": "Use fitting-internal CV for hyperparameters or thresholds; keep these holdout indices fixed",
}


def make_split(labels, groups) -> tuple[np.ndarray, np.ndarray]:
    y = binary_matrix(labels)
    groups = np.asarray(groups)
    if groups.shape != (len(y),):
        raise ValueError("Expected one group ID per training row")
    unique = np.unique(groups)
    # Include class-0 as well as class-1 presence. Mixed-label groups can have
    # both classes present. Group-level stratification approximates row balance.
    strata = np.array(
        [
            np.concatenate(
                [y[groups == g].max(axis=0), (1 - y[groups == g]).max(axis=0)]
            )
            for g in unique
        ]
    )
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=SPLIT_CONFIG["validation_fraction_of_groups"],
        random_state=SPLIT_CONFIG["seed"],
    )
    fit_groups, val_groups = next(splitter.split(np.zeros((len(unique), 1)), strata))
    fitting = np.flatnonzero(np.isin(groups, unique[fit_groups]))
    validation = np.flatnonzero(np.isin(groups, unique[val_groups]))
    validate_split(y, groups, fitting, validation)
    return fitting, validation


def validate_split(labels, groups, fitting, validation) -> None:
    y = binary_matrix(labels)
    fit, val = np.asarray(fitting), np.asarray(validation)
    combined = np.concatenate([fit, val])
    if (
        not len(fit)
        or not len(val)
        or not np.array_equal(np.sort(combined), np.arange(len(y)))
    ):
        raise ValueError(
            "Split must cover every row exactly once with nonempty disjoint partitions"
        )
    if set(np.asarray(groups)[fit]) & set(np.asarray(groups)[val]):
        raise ValueError("Near-duplicate groups cross the split")
    for indices in (fit, val):
        if any(len(np.unique(y[indices, i])) != 2 for i in range(len(CULTURES))):
            raise ValueError(
                "Both classes must be represented for every culture in both partitions"
            )


def split_diagnostics(texts, labels, groups, fitting, validation) -> dict:
    y = binary_matrix(labels)
    result = {"config": SPLIT_CONFIG, "group_overlap": 0, "partitions": {}}
    for name, indices in [("fitting", fitting), ("validation", validation)]:
        partition = y[indices]
        combinations = ["".join(map(str, row)) for row in partition.tolist()]
        lengths = np.array([len(texts[i]) for i in indices])
        result["partitions"][name] = {
            "rows": len(indices),
            "groups": len(np.unique(np.asarray(groups)[indices])),
            "positive_counts": dict(zip(CULTURES, partition.sum(axis=0).tolist())),
            "negative_counts": dict(
                zip(CULTURES, (1 - partition).sum(axis=0).tolist())
            ),
            "positive_rates": dict(zip(CULTURES, partition.mean(axis=0).tolist())),
            "label_combination_counts": {
                key: combinations.count(key) for key in sorted(set(combinations))
            },
            "character_length_mean": float(lengths.mean()),
            "character_length_median": float(np.median(lengths)),
        }
    all_combinations = {"".join(map(str, row)) for row in y.tolist()}
    result["combinations_absent_in_validation"] = sorted(
        all_combinations
        - result["partitions"]["validation"]["label_combination_counts"].keys()
    )
    return result
