"""Inter-annotator agreement: Krippendorff's alpha and pairwise kappa."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from judgelab.annotations import Annotations


def krippendorff_alpha(
    ann: Annotations,
    level: Literal["nominal", "ordinal", "interval"] = "nominal",
) -> float:
    """Krippendorff's alpha, handling missing labels.

    Use ``"ordinal"`` for rubric scores (1-5) where near-misses should count
    less than far misses; the order is ``ann.classes``. ``"interval"`` treats
    the class values themselves as numbers.
    """
    counts = ann.counts()  # (N, K)
    m = counts.sum(axis=1)
    pairable = m >= 2
    if not pairable.any():
        return float("nan")
    c = counts[pairable]
    # Coincidence matrix: o[c, k] = sum_u n_uc * (n_uk - [c==k]) / (m_u - 1)
    o = np.einsum("uc,uk->ck", c / (m[pairable, None] - 1), c) - np.diag((c / (m[pairable, None] - 1)).sum(axis=0))
    n_c = o.sum(axis=1)
    n = n_c.sum()
    delta = _distance(level, ann.classes, n_c)
    expected = (np.outer(n_c, n_c) * delta).sum()
    if expected == 0:
        return 1.0
    return float(1 - (n - 1) * (o * delta).sum() / expected)


def _distance(level: str, classes: list, n_c: np.ndarray) -> np.ndarray:
    k = len(classes)
    if level == "nominal":
        return 1.0 - np.eye(k)
    if level == "interval":
        v = np.asarray(classes, dtype=float)
        return (v[:, None] - v[None, :]) ** 2
    if level == "ordinal":
        cum = np.concatenate([[0.0], np.cumsum(n_c)])
        lo, hi = np.minimum.outer(np.arange(k), np.arange(k)), np.maximum.outer(np.arange(k), np.arange(k))
        return (cum[hi + 1] - cum[lo] - (n_c[lo] + n_c[hi]) / 2) ** 2
    raise ValueError(f"unknown level {level!r}")


def pairwise_agreement(ann: Annotations, min_overlap: int = 5) -> pd.DataFrame:
    """Raw agreement and Cohen's kappa for every annotator pair that labeled
    at least ``min_overlap`` items in common."""
    long = pd.DataFrame({"item": ann.item_idx, "ann": ann.annotator_idx, "label": ann.label})
    pairs = long.merge(long, on="item", suffixes=("_a", "_b"))
    pairs = pairs[pairs["ann_a"] < pairs["ann_b"]]
    labels = list(range(ann.n_classes))
    rows = []
    for (a, b), g in pairs.groupby(["ann_a", "ann_b"], sort=True):
        if len(g) < min_overlap:
            continue
        x, y = g["label_a"].to_numpy(), g["label_b"].to_numpy()
        kappa = cohen_kappa_score(x, y, labels=labels) if len(set(x) | set(y)) > 1 else np.nan
        rows.append(
            {
                "annotator_a": ann.annotators[a],
                "annotator_b": ann.annotators[b],
                "n_overlap": len(g),
                "agreement": float((x == y).mean()),
                "kappa": float(kappa),
            }
        )
    return pd.DataFrame(rows, columns=["annotator_a", "annotator_b", "n_overlap", "agreement", "kappa"])
