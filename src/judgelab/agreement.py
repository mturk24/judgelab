"""Inter-annotator agreement: Krippendorff's alpha, pairwise kappa, and a
check for annotators whose errors are correlated."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from judgelab.annotations import LLM, Annotations

if TYPE_CHECKING:
    from judgelab.aggregate import AggregationResult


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


def dependence_check(
    result: AggregationResult,
    annotators: Sequence[Hashable] | None = None,
    families: Mapping[Hashable, Hashable] | None = None,
    min_overlap: int = 20,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Annotator pairs that agree more than conditional independence predicts.

    Dawid-Skene (and :func:`judgelab.anchored_dawid_skene`) assume each
    annotator's errors depend only on the true class. Judges sharing a base
    model or prompt violate that: they make the *same* mistakes, and their
    agreement gets counted as independent evidence.

    For each pair (a, b) with at least ``min_overlap`` shared items, the
    expected agreement under the fitted model is
    ``mean_i sum_k q_i(k) sum_j conf_a[k, j] conf_b[k, j]``, where ``q_i`` is
    item i's posterior from the *other* annotators only (prior times their
    likelihoods, so the pair can't vouch for itself). Under independence the
    per-item agreements are independent Bernoulli(e_i), so the p-value is a
    one-sided parametric-bootstrap test of observed >= expected with
    ``n_boot`` draws (``(1 + #{sim >= obs}) / (1 + n_boot)``). It treats the
    fitted confusion matrices as known, which makes it conservative when
    annotators really are independent (the pair helped fit them; in
    simulation ~1% of null pairs fall below 0.05). With plain Dawid-Skene, correlated
    judges inflate each other's estimated accuracy, which inflates the
    expected agreement and costs power, so prefer an anchored result when
    humans are available. Correct for multiple pairs yourself (e.g.
    :func:`judgelab.calibrate.benjamini_yekutieli`).

    ``annotators`` defaults to the LLM judges (all annotators if kinds are
    unknown). ``families`` (``{annotator: family}``) adds ``family_a``,
    ``family_b`` and ``same_family`` columns, e.g. to compare within- and
    between-family excess with ``groupby("same_family")``.
    """
    if result.confusion is None or not len(result.confusion) or result.prior is None:
        raise ValueError("dependence_check needs a dawid_skene or anchored_dawid_skene result")
    ann = result.annotations
    if annotators is None:
        annotators = ann.of_kind(LLM) if ann.kinds else list(ann.annotators)
    idx = ann.annotators.get_indexer(list(annotators))
    if (idx < 0).any():
        raise KeyError("unknown annotators")
    conf, log_prior = result.confusion.array, np.log(result.prior.to_numpy())
    log_lik = np.log(conf)[ann.annotator_idx, :, ann.label]  # (L, K)
    codes = ann.codes
    rng = np.random.default_rng(seed)
    rows = []
    for x, a in enumerate(idx):
        for b in idx[x + 1 :]:
            both = np.flatnonzero(~np.isnan(codes[:, a]) & ~np.isnan(codes[:, b]))
            if len(both) < min_overlap:
                continue
            others = np.isin(ann.item_idx, both) & (ann.annotator_idx != a) & (ann.annotator_idx != b)
            pos = np.searchsorted(both, ann.item_idx[others])
            log_q = log_prior + np.column_stack(
                [np.bincount(pos, weights=log_lik[others, c], minlength=len(both)) for c in range(ann.n_classes)]
            )
            q = np.exp(log_q - log_q.max(axis=1, keepdims=True))
            q /= q.sum(axis=1, keepdims=True)
            e = q @ (conf[a] * conf[b]).sum(axis=1)
            obs = int((codes[both, a] == codes[both, b]).sum())
            sims = (rng.random((n_boot, len(both))) < e).sum(axis=1)
            sd = np.sqrt((e * (1 - e)).sum())
            row = {
                "annotator_a": ann.annotators[a],
                "annotator_b": ann.annotators[b],
                "n_overlap": len(both),
                "observed": obs / len(both),
                "expected": float(e.mean()),
                "excess": obs / len(both) - float(e.mean()),
                "z": (obs - e.sum()) / sd if sd > 0 else np.nan,
                "p_value": (1 + int((sims >= obs).sum())) / (1 + n_boot),
            }
            if families is not None:
                fa, fb = families.get(row["annotator_a"]), families.get(row["annotator_b"])
                row.update(family_a=fa, family_b=fb, same_family=fa is not None and fa == fb)
            rows.append(row)
    cols = ["annotator_a", "annotator_b", "n_overlap", "observed", "expected", "excess", "z", "p_value"]
    if families is not None:
        cols += ["family_a", "family_b", "same_family"]
    return pd.DataFrame(rows, columns=cols).sort_values("excess", ascending=False, ignore_index=True)
