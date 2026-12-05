"""Exact cosine search. The index contains only a single fitting partition."""

import numpy as np

from ..data import binary_matrix


def unit_vectors(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite embedding matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero embedding has undefined cosine")
    return values / norms


class RetrievalIndex:
    def __init__(self, row_ids, groups, texts, labels, embeddings):
        self.ids, self.groups = np.asarray(row_ids), np.asarray(groups)
        self.texts, self.y = list(texts), binary_matrix(labels)
        self.x = unit_vectors(embeddings)
        if len(set(self.ids.tolist())) != len(self.ids) or any(
            len(x) != len(self.ids) for x in (self.groups, self.texts, self.y, self.x)
        ):
            raise ValueError("Index inputs must align with unique row IDs")

    def query(self, row_id, group, embedding, k, *, random=False, seed=42):
        if row_id in self.ids or (group is not None and group in self.groups):
            raise ValueError(
                "Query row or near-duplicate group leaks into fitting index"
            )
        if not 1 <= k <= len(self.ids):
            raise ValueError("Invalid neighbor count")
        cosine = self.x @ unit_vectors(np.asarray(embedding).reshape(1, -1))[0]
        # Cosine ties use stable original row IDs, never source array order.
        order = np.lexsort((self.ids, -cosine))
        if random:
            order = np.random.default_rng(
                np.random.SeedSequence([seed, int(row_id)])
            ).permutation(np.argsort(self.ids))
        return [
            dict(
                row_id=int(self.ids[j]),
                group_id=int(self.groups[j]),
                text=self.texts[j],
                similarity=float(np.clip(cosine[j], -1, 1)),
                labels=self.y[j].tolist(),
            )
            for j in order[:k]
        ]


def vote(neighbors, weighted=False):
    if not neighbors:
        raise ValueError("Cannot vote without neighbors")
    labels = binary_matrix([n["labels"] for n in neighbors])
    weights = (
        np.maximum(0, [n["similarity"] for n in neighbors])
        if weighted
        else np.ones(len(labels))
    )
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite similarity")
    # Preregistered zero-mass fallback is uniform voting, not dummy labels.
    if weights.sum() == 0:
        weights = np.ones(len(labels))
    weights = weights / weights.sum()
    return weights @ labels
