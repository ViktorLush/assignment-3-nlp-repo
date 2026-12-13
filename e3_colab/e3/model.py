"""E3-D scores: hybrid logistic probabilities plus a cultural residual."""

import itertools
from dataclasses import dataclass

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .data import CULTURES, SEED, binary_matrix

WORD = dict(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=2,
    max_df=1.0,
    max_features=30000,
    sublinear_tf=True,
    lowercase=True,
    strip_accents=None,
    norm="l2",
    use_idf=True,
    smooth_idf=True,
    binary=False,
    token_pattern=r"(?u)\b\w\w+\b",
)
CHAR = dict(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=2,
    max_df=1.0,
    max_features=50000,
    sublinear_tf=True,
    lowercase=True,
    strip_accents=None,
    norm="l2",
    use_idf=True,
    smooth_idf=True,
    binary=False,
)
GRID = dict(
    lam=(0.0, 0.5, 1.0),
    beta=(0.25, 0.5),
    knn=(5, 15),
    k=(8, 12),
    scope=("all", "disputed"),
    tau=(1.0,),
    shrink=(8.0,),
)


@dataclass
class Bundle:
    texts: np.ndarray
    labels: np.ndarray
    embeddings: np.ndarray
    group_ids: np.ndarray


def macro_f1(y_true, y_pred):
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
    return float(np.mean(scores)), dict(zip(CULTURES, scores))


def decide(scores):
    return (np.asarray(scores) >= 0.5).astype(np.int64)


def validate_folds(y, groups, folds, n_splits):
    groups = np.asarray(groups)
    folds = np.asarray(folds)
    if folds.shape != (len(y),) or set(folds.tolist()) != set(range(n_splits)):
        raise ValueError("Invalid fold allocation")
    for group in np.unique(groups):
        if len(np.unique(folds[groups == group])) != 1:
            raise ValueError("Group crosses CV folds")
    for fold in range(n_splits):
        for mask in (folds == fold, folds != fold):
            if any(len(np.unique(y[mask, i])) != 2 for i in range(len(CULTURES))):
                raise ValueError("Every fold partition must contain both classes for each culture")


def grouped_folds(y, groups, n_splits):
    y = binary_matrix(y)
    groups = np.asarray(groups)
    if groups.shape != (len(y),):
        raise ValueError("One group ID is required per row")
    unique = np.unique(groups)
    strata = np.array(
        [
            np.r_[y[groups == group].max(axis=0), (1 - y[groups == group]).max(axis=0)]
            for group in unique
        ]
    )
    splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    folds = np.full(len(y), -1, dtype=int)
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros((len(unique), 1)), strata)):
        folds[np.isin(groups, unique[held_out])] = fold
    validate_folds(y, groups, folds, n_splits)
    return folds


def l2_normalize(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite embedding matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero embedding")
    return values / norms


def disputed_mask(y):
    y = np.asarray(y)
    return y.max(axis=1) != y.min(axis=1)


def soft_assign(points, centroids, tau):
    if tau <= 0:
        raise ValueError("Soft-assignment temperature must be positive")
    points = l2_normalize(points)
    centroids = l2_normalize(centroids)
    distance2 = np.maximum(0.0, 2.0 - 2.0 * (points @ centroids.T))
    logits = -distance2 / tau
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    totals = weights.sum(axis=1, keepdims=True)
    if np.any(totals <= 0) or not np.isfinite(weights).all():
        raise ValueError("Soft assignment is not a finite distribution")
    return weights / totals


@dataclass(frozen=True)
class TopicModel:
    centroids: np.ndarray
    profiles: np.ndarray
    tau: float

    def residual(self, points):
        return soft_assign(points, self.centroids, self.tau) @ self.profiles


def fit_topics(points, y, k, scope, tau, shrink):
    if shrink < 0 or scope not in {"all", "disputed"}:
        raise ValueError("Invalid topic settings")
    points = l2_normalize(points)
    y = np.asarray(y)
    if len(points) != len(y):
        raise ValueError("Embeddings and labels must describe the same rows")
    if scope == "disputed":
        pool = np.flatnonzero(disputed_mask(y))
        if len(pool) < 2:
            pool = np.arange(len(points))
    else:
        pool = np.arange(len(points))
    effective_k = int(min(k, len(pool)))
    if effective_k < 2:
        raise ValueError("At least two rows are required to fit topics")
    model = KMeans(n_clusters=effective_k, n_init=10, random_state=SEED)
    model.fit(points[pool])
    centroids = l2_normalize(model.cluster_centers_)
    responsibility = soft_assign(points, centroids, tau)
    residual = y - y.mean(axis=1, keepdims=True)
    mass = responsibility.sum(axis=0)
    profiles = (responsibility.T @ residual) / (mass[:, None] + shrink)
    return TopicModel(centroids=centroids, profiles=profiles, tau=float(tau))


def knn_residuals(fit_points, fit_residual, query_points, fit_ids, query_ids, k):
    if k < 1:
        raise ValueError("Neighbor count must be positive")
    fit_ids = np.asarray(fit_ids, dtype=int)
    query_ids = np.asarray(query_ids, dtype=int)
    if set(fit_ids.tolist()) & set(query_ids.tolist()):
        raise ValueError("Query row leaks into the neighbor index")
    fit_points = l2_normalize(fit_points)
    query_points = l2_normalize(query_points)
    neighbors = min(int(k), len(fit_points))
    similarity = query_points @ fit_points.T
    chosen = np.argpartition(-similarity, kth=neighbors - 1, axis=1)[:, :neighbors]
    rows = np.arange(len(query_points))[:, None]
    picked = similarity[rows, chosen]
    order = np.argsort(-picked, axis=1)
    chosen = chosen[rows, order]
    picked = picked[rows, order]
    weights = np.maximum(picked, 0.0)
    empty = weights.sum(axis=1) == 0
    weights[empty] = 1.0
    weights /= weights.sum(axis=1, keepdims=True)
    gathered = np.asarray(fit_residual, dtype=float)[chosen]
    return np.einsum("nk,nkd->nd", weights, gathered)


def vectorizer():
    return FeatureUnion(
        [("word", TfidfVectorizer(**WORD)), ("char", TfidfVectorizer(**CHAR))],
        n_jobs=1,
    )


def hybrid_features(fit_texts, eval_texts, fit_embeddings, eval_embeddings):
    features = vectorizer()
    fit_lexical = normalize(features.fit_transform(fit_texts), copy=False)
    eval_lexical = normalize(features.transform(eval_texts), copy=False)
    return (
        sparse.hstack([fit_lexical, sparse.csr_matrix(fit_embeddings)], format="csr"),
        sparse.hstack([eval_lexical, sparse.csr_matrix(eval_embeddings)], format="csr"),
    )


def logistic_probabilities(x_train, y_train, x_eval):
    heads = MultiOutputClassifier(
        LogisticRegression(
            C=0.3,
            solver="liblinear",
            max_iter=1000,
            tol=1e-4,
            fit_intercept=True,
            class_weight=None,
            random_state=SEED,
        ),
        n_jobs=1,
    )
    with threadpool_limits(limits=1):
        heads.fit(x_train, y_train)
        probabilities = np.column_stack([column[:, 1] for column in heads.predict_proba(x_eval)])
    if probabilities.shape != (x_eval.shape[0], 5) or not np.isfinite(probabilities).all():
        raise ValueError("Expected finite probabilities with one column per culture")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilities must lie in [0, 1]")
    return probabilities


def make_cache(bundle, fit_ids, eval_ids):
    fit_ids = np.asarray(fit_ids, dtype=int)
    eval_ids = np.asarray(eval_ids, dtype=int)
    x_train, x_eval = hybrid_features(
        bundle.texts[fit_ids],
        bundle.texts[eval_ids],
        bundle.embeddings[fit_ids],
        bundle.embeddings[eval_ids],
    )
    return (
        fit_ids,
        eval_ids,
        bundle.embeddings[fit_ids],
        bundle.embeddings[eval_ids],
        logistic_probabilities(x_train, bundle.labels[fit_ids], x_eval),
    )


def e3d_scores(bundle, cache, params):
    fit_ids, eval_ids, fit_embeddings, eval_embeddings, hybrid = cache
    topic = fit_topics(
        fit_embeddings,
        bundle.labels[fit_ids],
        k=params["k"],
        scope=params["scope"],
        tau=params["tau"],
        shrink=params["shrink"],
    )
    correction = topic.residual(eval_embeddings)
    train_labels = bundle.labels[fit_ids]
    local = knn_residuals(
        fit_embeddings,
        train_labels - train_labels.mean(axis=1, keepdims=True),
        eval_embeddings,
        fit_ids,
        eval_ids,
        params["knn"],
    )
    correction = (1.0 - params["beta"]) * correction + params["beta"] * local
    return hybrid + params["lam"] * correction


def parameter_grid():
    keys = list(GRID)
    for values in itertools.product(*(GRID[key] for key in keys)):
        yield dict(zip(keys, values))


def simpler(candidate, current):
    for key in ("lam", "k", "beta", "knn", "tau"):
        if candidate[key] != current[key]:
            return candidate[key] < current[key]
    return candidate["scope"] == "all" and current["scope"] != "all"


def select_parameters(bundle, train_ids):
    train_ids = np.asarray(train_ids, dtype=int)
    inner = grouped_folds(bundle.labels[train_ids], bundle.group_ids[train_ids], n_splits=3)
    caches = [
        make_cache(bundle, train_ids[inner != fold], train_ids[inner == fold]) for fold in range(3)
    ]
    best = None
    best_score = None
    for params in parameter_grid():
        fold_scores = []
        for cache in caches:
            scores = e3d_scores(bundle, cache, params)
            fold_scores.append(macro_f1(bundle.labels[cache[1]], decide(scores))[0])
        score = float(np.mean(fold_scores))
        if best is None or score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and simpler(params, best)
        ):
            best = dict(params)
            best_score = score
    return best, best_score


def predict_test(bundle, test_texts, test_embeddings, params):
    n_train = len(bundle.texts)
    test_ids = np.arange(len(test_texts)) + n_train
    x_train, x_eval = hybrid_features(
        bundle.texts, test_texts, bundle.embeddings, test_embeddings
    )
    cache = (
        np.arange(n_train),
        test_ids,
        bundle.embeddings,
        test_embeddings,
        logistic_probabilities(x_train, bundle.labels, x_eval),
    )
    return decide(e3d_scores(bundle, cache, params))
