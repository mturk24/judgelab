"""Pairwise comparisons labeled by several raters (humans and/or LLM judges).

Build :func:`pair_annotations`, aggregate with :func:`judgelab.dawid_skene`
(or :func:`judgelab.crowdlab`), then :func:`position_bias` shows which raters
favour whichever response is shown first.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping

import numpy as np
import pandas as pd

from judgelab.aggregate import AggregationResult
from judgelab.annotations import Annotations

A, B, TIE = "a", "b", "tie"


def pair_annotations(
    df: pd.DataFrame,
    pair_col: str = "pair_id",
    rater_col: str = "rater",
    choice_col: str = "choice",
    allow_ties: bool = False,
    kinds: Mapping[Hashable, str] | None = None,
) -> Annotations:
    """Multi-rater preferences as :class:`~judgelab.Annotations`.

    ``choice`` is ``"a"`` or ``"b"`` (or ``"tie"`` if ``allow_ties``):
    the slot *as shown to that rater*. Keep a and b in display order so
    position bias is measurable; if raters saw different orders, normalise
    to one canonical order first and you lose that signal.
    """
    classes = [A, B, TIE] if allow_ties else [A, B]
    return Annotations.from_long(df, pair_col, rater_col, choice_col, classes=classes, kinds=kinds)


def position_bias(result: AggregationResult) -> pd.DataFrame:
    """Per-rater position bias from a Dawid-Skene result on pair annotations.

    ``bias = P(says a | b is better) - P(says b | a is better)``: positive
    means the rater favours whichever response is shown first. Unlike the raw
    rate of picking "a", this isn't fooled by datasets where a really is
    usually better.
    """
    if not result.confusion:
        raise ValueError("position_bias needs a dawid_skene result (it uses the confusion matrices)")
    ann = result.annotations
    said_a = np.bincount(ann.annotator_idx, weights=ann.label == ann.classes.index(A), minlength=ann.n_annotators)
    rate_a = said_a / ann.n_labels_per_annotator
    rows = {}
    for m, (rater, conf) in enumerate(result.confusion.items()):
        a_given_b, b_given_a = conf.loc[B, A], conf.loc[A, B]
        rows[rater] = {
            "n_labels": int(ann.n_labels_per_annotator[m]),
            "rate_a": float(rate_a[m]),
            "p_a_given_b_better": a_given_b,
            "p_b_given_a_better": b_given_a,
            "bias": a_given_b - b_given_a,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "rater"
    return out.sort_values("bias", ascending=False)
