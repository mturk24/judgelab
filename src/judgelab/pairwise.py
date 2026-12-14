"""Pairwise comparisons labeled by several raters (humans and/or LLM judges).

Build :func:`pair_annotations`, aggregate with :func:`judgelab.dawid_skene`
(or :func:`judgelab.crowdlab`), then :func:`position_bias` shows which raters
favor whichever response is shown first. If raters judged each pair in both
display orders, :func:`order_consistency` measures position effects
directly and :func:`swapped_annotations` merges the two verdicts.
:func:`upset_agreement` checks whether a judge backs humans who pick the
weaker model as often as other humans do.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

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
    position bias is measurable; if raters saw different orders, normalizing
    to one canonical order loses that signal (if each rater saw both orders,
    use :func:`swapped_annotations` and :func:`order_consistency`).
    """
    classes = [A, B, TIE] if allow_ties else [A, B]
    return Annotations.from_long(df, pair_col, rater_col, choice_col, classes=classes, kinds=kinds)


def position_bias(result: AggregationResult) -> pd.DataFrame:
    """Per-rater position bias from a Dawid-Skene result on pair annotations.

    ``bias = P(says a | b is better) - P(says b | a is better)``: positive
    means the rater favors whichever response is shown first. Unlike the raw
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


def _canonical(df, item_col, rater_col, order_col, choice_col) -> pd.DataFrame:
    out = df[[item_col, rater_col, order_col, choice_col]].copy()
    out.columns = ["item", "rater", "order", "choice"]
    if not out["order"].isin(["ab", "ba"]).all():
        raise ValueError(f"{order_col} must be 'ab' or 'ba'")
    if not out["choice"].isin([A, B, TIE]).all():
        raise ValueError(f"{choice_col} must be 'a', 'b' or 'tie' (slot as shown)")
    if out.duplicated(["item", "rater", "order"]).any():
        raise ValueError("duplicate (item, rater, order) rows")
    flip = (out["order"] == "ba") & (out["choice"] != TIE)
    out["label"] = out["choice"].where(~flip, out["choice"].map({A: B, B: A}))
    return out


def order_consistency(
    df: pd.DataFrame,
    item_col: str = "item_id",
    rater_col: str = "rater",
    order_col: str = "order",
    choice_col: str = "choice",
) -> pd.DataFrame:
    """Per-rater position effects when items were judged in both display orders.

    One row per (item, rater, order): ``order`` is ``"ab"`` (canonical
    response a shown first) or ``"ba"``, and ``choice`` is ``"a"``, ``"b"``
    or ``"tie"`` *as shown* (``"a"`` = first slot). Columns:

    - ``consistency``: share of both-order pairs with the same canonical
      verdict in both orders.
    - ``primacy_rate``: share of non-tie ratings that pick the first slot
      (0.5 for an unbiased rater when every item is shown both ways).
    - ``position_bias``: over both-order pairs, (picked the first slot both
      times - picked the second slot both times) / pairs, in [-1, 1];
      positive favors the first slot. Unlike :func:`position_bias`, needs no
      consensus or model.
    - ``tie_rate``: share of all ratings that are ties.
    """
    c = _canonical(df, item_col, rater_col, order_col, choice_col)
    wide = c.pivot(index=["rater", "item"], columns="order", values=["label", "choice"]).dropna()
    rows = {}
    for rater, g in c.groupby("rater", sort=True):
        decided = g[g["choice"] != TIE]
        rows[rater] = {
            "n_ratings": len(g),
            "n_pairs": 0,
            "consistency": np.nan,
            "primacy_rate": (decided["choice"] == A).mean() if len(decided) else np.nan,
            "position_bias": np.nan,
            "tie_rate": (g["choice"] == TIE).mean(),
        }
    for rater, w in wide.groupby(level="rater"):
        first = (w[("choice", "ab")] == A) & (w[("choice", "ba")] == A)
        second = (w[("choice", "ab")] == B) & (w[("choice", "ba")] == B)
        rows[rater].update(
            n_pairs=len(w),
            consistency=(w[("label", "ab")] == w[("label", "ba")]).mean(),
            position_bias=(first.sum() - second.sum()) / len(w),
        )
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "rater"
    return out


def swapped_annotations(
    df: pd.DataFrame,
    item_col: str = "item_id",
    rater_col: str = "rater",
    order_col: str = "order",
    choice_col: str = "choice",
    inconsistent: str = "tie",
    kinds: Mapping[Hashable, str] | None = None,
) -> Annotations:
    """One canonical label per (item, rater) from both-order judgments.

    Input as in :func:`order_consistency`. Labels are ``"a"``, ``"b"``,
    ``"tie"`` in canonical order. A pair whose two verdicts differ becomes a
    tie (``inconsistent="tie"``, the MT-Bench convention) or is dropped
    (``"drop"``). Items judged in only one order keep that verdict.
    """
    if inconsistent not in ("tie", "drop"):
        raise ValueError("inconsistent must be 'tie' or 'drop'")
    c = _canonical(df, item_col, rater_col, order_col, choice_col)
    g = c.groupby(["item", "rater"], sort=False)["label"]
    first, n_unique = g.first(), g.nunique()
    labels = first.where(n_unique == 1, TIE if inconsistent == "tie" else None).dropna()
    long = labels.rename("label").reset_index()
    return Annotations.from_long(long, "item", "rater", "label", classes=[A, B, TIE], kinds=kinds)


def upset_agreement(
    df: pd.DataFrame,
    judges: Hashable | Sequence[Hashable],
    strength: Mapping[Hashable, float] | Sequence[Hashable] | None = None,
    min_gap: float = 0.0,
    item_col: str = "item_id",
    rater_col: str = "rater",
    model_a_col: str = "model_a",
    model_b_col: str = "model_b",
    choice_col: str = "choice",
    a: Hashable = A,
    b: Hashable = B,
    matched: bool = True,
) -> pd.DataFrame:
    """How often a judge backs a human who picked the weaker model, vs how
    often a second human does.

    ``df`` has one row per (item, rater) with the two models compared and
    the choice (``a`` / ``b`` name the values meaning model_a / model_b
    won; anything else is a tie). Raters in ``judges`` are LLM judges; all
    others are humans. An *upset* is a human label picking the model with
    lower ``strength`` (a ``{model: score}`` map, a list ordered weakest to
    strongest, or by default each model's win rate in the human labels,
    ties counting half). Only items whose strength gap is ``>= min_gap``
    (and nonzero) count.

    For every upset label, each *other* human on the item and each judge on
    the item is a comparator; agreement = the comparator also picks the
    underdog. Rows: comparator ("human" baseline, then each judge) x
    ``comparator_ties`` ("included": a comparator tie counts as
    disagreement; "excluded": those pairs are dropped), with ``agreement``
    and ``n`` (number of upset-comparator pairs; pairs on the same item are
    not independent).

    ``matched=True`` (default) keeps only upset labels on items with at least
    one other human label, so judges and the human baseline are scored on the
    same upsets. With ``matched=False`` judges are also scored on upsets no
    second human saw, which compares different item sets.
    """
    judges = [judges] if isinstance(judges, str) or not isinstance(judges, Sequence) else list(judges)
    d = df[[item_col, rater_col, model_a_col, model_b_col, choice_col]].copy()
    d.columns = ["item", "rater", "ma", "mb", "choice"]
    d["side"] = np.select([d["choice"] == a, d["choice"] == b], ["a", "b"], "tie")
    is_judge = d["rater"].isin(judges)
    humans = d[~is_judge]

    if strength is None:
        score = pd.concat(
            [
                pd.DataFrame({"m": humans["ma"], "s": humans["side"].map({"a": 1.0, "b": 0.0, "tie": 0.5})}),
                pd.DataFrame({"m": humans["mb"], "s": humans["side"].map({"a": 0.0, "b": 1.0, "tie": 0.5})}),
            ]
        )
        strength = score.groupby("m")["s"].mean().to_dict()
    elif not isinstance(strength, Mapping):
        strength = {m: float(r) for r, m in enumerate(strength)}
    missing = (set(d["ma"]) | set(d["mb"])) - set(strength)
    if missing:
        raise KeyError(f"no strength for models: {sorted(map(str, missing))}")
    sa, sb = d["ma"].map(strength), d["mb"].map(strength)
    gap = (sa - sb).abs()
    d["under"] = np.where(sa < sb, "a", "b")
    d = d[(gap > 0) & (gap >= min_gap)]

    upsets = d[~d["rater"].isin(judges) & (d["side"] == d["under"])][["item", "rater", "under"]]
    if matched:
        n_humans = d[~d["rater"].isin(judges)].groupby("item").size()
        upsets = upsets[upsets["item"].map(n_humans) >= 2]
    pairs = upsets.merge(d[["item", "rater", "side"]], on="item", suffixes=("", "_c"))
    pairs = pairs[pairs["rater"] != pairs["rater_c"]]
    pairs["comparator"] = np.where(pairs["rater_c"].isin(judges), pairs["rater_c"], "human")
    pairs["agree"] = pairs["side"] == pairs["under"]
    rows = []
    for comp in ["human", *judges]:
        p = pairs[pairs["comparator"] == comp]
        for ties, q in (("included", p), ("excluded", p[p["side"] != "tie"])):
            rows.append({"comparator": comp, "comparator_ties": ties, "agreement": q["agree"].mean() if len(q) else np.nan, "n": len(q)})
    return pd.DataFrame(rows)
