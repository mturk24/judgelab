"""Ways to get out-of-sample ``pred_probs`` for CROWDLAB without a task model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.base import ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from judgelab.aggregate import majority_vote
from judgelab.annotations import Annotations


def from_embeddings(
    ann: Annotations,
    embeddings: np.ndarray,
    model: ClassifierMixin | None = None,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Cross-validated class probabilities from a classifier trained on item
    embeddings against the majority-vote labels.

    ``embeddings`` rows must align with ``ann.items``. Every class needs at
    least ``n_folds`` majority-vote items.
    """
    embeddings = np.asarray(embeddings)
    if len(embeddings) != ann.n_items:
        raise ValueError(f"{len(embeddings)} embeddings for {ann.n_items} items")
    mv = majority_vote(ann).posterior.to_numpy().argmax(axis=1)
    per_class = np.bincount(mv, minlength=ann.n_classes)
    if (small := per_class < n_folds).any():
        raise ValueError(
            f"classes {[ann.classes[k] for k in np.flatnonzero(small)]} have fewer than "
            f"{n_folds} majority-vote items; lower n_folds or merge classes"
        )
    model = clone(model) if model is not None else LogisticRegression(max_iter=1000)
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return cross_val_predict(model, embeddings, mv, cv=folds, method="predict_proba")


def from_judge_logprobs(
    ann: Annotations,
    logprobs: Sequence[Mapping[object, float]],
    floor: float = -20.0,
) -> np.ndarray:
    """Turn a judge's log-probabilities over the label tokens into pred_probs.

    ``logprobs[i]`` maps class -> logprob for ``ann.items[i]`` (e.g. the
    top-logprobs of the score token). Classes the API didn't return get
    ``floor``. Each row is renormalized over ``ann.classes``.

    The judge whose logprobs you use should *not* also be a column in
    ``ann``; drop it with ``ann.select(...)`` first.
    """
    if len(logprobs) != ann.n_items:
        raise ValueError(f"{len(logprobs)} logprob rows for {ann.n_items} items")
    lp = np.array([[row.get(c, floor) for c in ann.classes] for row in logprobs], dtype=float)
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)
