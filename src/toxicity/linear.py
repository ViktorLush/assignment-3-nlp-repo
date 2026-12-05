"""Fold-local sparse lexical/embedding features and independent L2 heads."""

from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .models import make_model, probabilities


def feature_matrices(
    kind, fit_texts, evaluation_texts, embeddings_fit, embeddings_eval, alpha=1.0
):
    """Unit lexical block vs unit semantic block, without densifying TF-IDF."""
    if kind == "semantic":
        return embeddings_fit, embeddings_eval
    vectorizer = make_model().named_steps["features"]
    xf = normalize(vectorizer.fit_transform(fit_texts), copy=False)
    xv = normalize(vectorizer.transform(evaluation_texts), copy=False)
    return (
        sparse.hstack([xf, sparse.csr_matrix(alpha * embeddings_fit)], format="csr"),
        sparse.hstack([xv, sparse.csr_matrix(alpha * embeddings_eval)], format="csr"),
    )


def fit_linear(
    kind, C, alpha, fit_texts, fit_y, eval_texts, fit_embeddings, eval_embeddings
):
    xf, xv = feature_matrices(
        kind, fit_texts, eval_texts, fit_embeddings, eval_embeddings, alpha
    )
    heads = make_model().named_steps["classifier"].set_params(estimator__C=C)
    with threadpool_limits(limits=1):
        heads.fit(xf, fit_y)
        pt, pv = probabilities(heads, xf), probabilities(heads, xv)
    return (
        pt,
        pv,
        {
            "dimensions": xf.shape[1],
            "trainable_parameters": int(
                sum(h.coef_.size + h.intercept_.size for h in heads.estimators_)
            ),
        },
    )
