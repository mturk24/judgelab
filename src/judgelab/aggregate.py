"""Turn multiple noisy labels per item into one consensus label.

Three methods, all returning an :class:`AggregationResult`:

- :func:`majority_vote` -- baseline; every annotator counts equally.
- :func:`dawid_skene` -- needs no model. Learns a confusion matrix per
  annotator by EM, so a judge that is lenient on one class is down-weighted
  only for that class.
- :func:`crowdlab` -- cleanlab's CROWDLAB. Needs out-of-sample ``pred_probs``
  from a model that is *not* one of the annotators (see
  :mod:`judgelab.pred_probs`).

All computations are over the sparse label list, so they scale to
crowdsourcing datasets with thousands of annotators.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from judgelab.annotations import HUMAN, Annotations


class ConfusionMatrices(Mapping):
    """Read-only ``{annotator: DataFrame}`` view over an (M, K, K) array of
    P(given label | true class); DataFrames are built on access."""

    def __init__(self, ann: Annotations, array: np.ndarray | None = None):
        self._ann = ann
        self.array = array

    def __getitem__(self, annotator) -> pd.DataFrame:
        if self.array is None:
            raise KeyError(annotator)
        m = self._ann.annotators.get_loc(annotator)
        classes = self._ann.classes
        return pd.DataFrame(
            self.array[m], index=pd.Index(classes, name="true"), columns=pd.Index(classes, name="given")
        )

    def __iter__(self) -> Iterator:
        return iter(self._ann.annotators if self.array is not None else [])

    def __len__(self) -> int:
        return 0 if self.array is None else self._ann.n_annotators


@dataclass
class AggregationResult:
    method: str
    annotations: Annotations
    consensus: pd.Series
    """Consensus label per item (decoded to the original class values)."""
    quality: pd.Series
    """Confidence in the consensus label, in [0, 1]; low means review it."""
    annotator_stats: pd.DataFrame
    posterior: pd.DataFrame | None = None
    """P(true class | labels) per item; None for CROWDLAB."""
    confusion: ConfusionMatrices | None = None
    """Estimated P(given label | true class) per annotator (Dawid-Skene only)."""
    prior: pd.Series | None = None
    """Estimated class prevalence (Dawid-Skene only)."""

    def __post_init__(self) -> None:
        if self.confusion is None:
            self.confusion = ConfusionMatrices(self.annotations)

    def flagged(self, threshold: float = 0.6) -> pd.DataFrame:
        """Items whose consensus quality is below ``threshold``, worst first,
        alongside every label they received."""
        low = self.quality[self.quality < threshold].sort_values()
        labels = self.annotations.to_frame(items=low.index)
        return pd.concat(
            [self.consensus.loc[low.index].rename("consensus"), low.rename("quality"), labels],
            axis=1,
        )

    def summary(self) -> pd.DataFrame:
        """Per-item table: consensus, quality, number of labels."""
        n_labels = pd.Series(self.annotations.n_labels_per_item, index=self.annotations.items)
        return pd.DataFrame({"consensus": self.consensus, "quality": self.quality, "n_labels": n_labels})


def majority_vote(ann: Annotations) -> AggregationResult:
    """Plurality vote. Ties go to the more common class overall."""
    counts = ann.counts()
    posterior = counts / counts.sum(axis=1, keepdims=True)
    prior = counts.sum(axis=0)
    # Break ties by overall class frequency; the nudge is far below one vote.
    codes = np.argmax(counts + 1e-6 * prior / prior.sum(), axis=1)
    return _result("majority_vote", ann, codes, posterior[np.arange(len(codes)), codes], posterior)


def dawid_skene(
    ann: Annotations,
    smoothing: float = 0.5,
    diag_prior: float | str = "auto",
    one_coin: bool = False,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> AggregationResult:
    """Dawid & Skene (1979) EM, initialized from majority vote.

    ``smoothing`` is a Dirichlet pseudocount added to every confusion-matrix
    cell so annotators with few labels don't get degenerate 0/1 estimates.
    ``diag_prior`` adds extra pseudocounts on the diagonal, encoding "annotators
    are probably better than chance"; it keeps sparse annotators' labels from
    being reinterpreted as a different class. The default ``"auto"`` picks it
    from the data's redundancy (:func:`auto_diag_prior`): 0 when items have
    several labels, growing as items approach one label each. Pass a float to
    set it yourself (``0`` is classic Dawid-Skene).

    ``one_coin=True`` fits one accuracy per annotator instead of a full
    K x K confusion matrix (errors spread evenly over the other classes).
    Far fewer parameters, which can help when annotators have only tens of
    labels each, but it is not uniformly safer: with many low-volume or
    constant labelers it can also collapse onto one class. Check the
    consensus against majority vote before trusting it.

    Dawid-Skene needs redundancy. Below 2 labels per item on average a
    warning recommends :func:`majority_vote`. Separately, a warning is
    raised when a class's estimated prevalence falls below a third of its
    share of the raw votes (a collapsed class).
    """
    r = ann.n_labels_per_item.mean()
    if r < 2:
        warnings.warn(
            f"only {r:.2f} labels per item on average: Dawid-Skene has little redundancy to learn "
            "annotator confusions from and is usually no better than majority_vote here (prefer it).",
            stacklevel=2,
        )
    post, prior, conf = _em(ann, smoothing, _diag(ann, diag_prior), one_coin, max_iter, tol)

    counts = ann.counts()
    vote_share = counts.sum(axis=0) / counts.sum()
    low = prior < vote_share / 3
    if low.any():
        warnings.warn(
            f"Dawid-Skene collapsed class(es) {[c for c, x in zip(ann.classes, low) if x]}: estimated prevalence "
            f"{[round(float(p), 3) for p in prior[low]]} vs raw vote share "
            f"{[round(float(v), 3) for v in vote_share[low]]}. Common causes: few "
            "labels per item, or many annotators with few labels each (or who give one label to "
            "everything); try a larger diag_prior, drop constant labelers, or use majority_vote.",
            stacklevel=2,
        )

    i, m, j = ann.item_idx, ann.annotator_idx, ann.label
    codes = post.argmax(axis=1)
    result = _result("dawid_skene", ann, codes, post.max(axis=1), post)
    # Expected accuracy of each annotator on the items they labeled.
    est_acc = np.bincount(m, weights=post[i, j], minlength=ann.n_annotators) / ann.n_labels_per_annotator
    result.annotator_stats.insert(1 if ann.kinds else 0, "est_accuracy", est_acc)
    result.confusion = ConfusionMatrices(ann, conf)
    result.prior = pd.Series(prior, index=ann.classes, name="prior")
    return result


def auto_diag_prior(ann: Annotations) -> float:
    """The diagonal pseudocount ``dawid_skene(diag_prior="auto")`` uses:
    ``min(AUTO_DIAG_MAX, (AUTO_DIAG_SCALE / s) ** 2)``, where ``s`` is the
    mean number of *other* labels on a label's item, ``sum n_i (n_i - 1) /
    sum n_i`` for n_i labels on item i.

    ``s`` measures how much evidence each label gives about its annotator's
    confusion matrix. With 5 labels per item s = 4 and the prior is ~0.25
    pseudocounts (negligible); with mostly one label per item s is near 0
    and the prior takes over, which stops EM from relabeling singleton
    items into a collapsed class. This is an empirical rule: the constants
    were chosen on five public datasets (``experiments/diag_prior_grid.py``),
    where "auto" is within 0.01 of the best of {0, 1, 2, 5, 10, 20} on
    every one. It does not make DS beat majority vote when there is little
    to aggregate (MT-Bench); it only stops DS from falling far below it.
    """
    n = ann.n_labels_per_item.astype(float)
    s = (n * (n - 1)).sum() / n.sum()
    return float(min(AUTO_DIAG_MAX, (AUTO_DIAG_SCALE / s) ** 2)) if s > 0 else AUTO_DIAG_MAX


AUTO_DIAG_SCALE = 2.0
AUTO_DIAG_MAX = 20.0


def _diag(ann: Annotations, diag_prior: float | str) -> float:
    if isinstance(diag_prior, str):
        if diag_prior != "auto":
            raise ValueError(f"diag_prior must be a number or 'auto', not {diag_prior!r}")
        return auto_diag_prior(ann)
    return float(diag_prior)


def _em(ann, smoothing, diag_prior, one_coin, max_iter, tol, clamp=None, weights=None):
    """Dawid-Skene EM. ``clamp=(rows, post)`` fixes the posterior of some
    items (gold labels); ``weights`` (M,) scale each annotator's
    log-likelihood in the E-step. Returns (posterior, prior, confusion)."""
    counts = ann.counts()
    post = counts / counts.sum(axis=1, keepdims=True)
    if clamp is not None:
        post[clamp[0]] = clamp[1]
    for _ in range(max_iter):
        prior, conf = _m_step(ann, post, smoothing, diag_prior, one_coin)
        new_post = _e_step(ann, prior, conf, weights)
        if clamp is not None:
            new_post[clamp[0]] = clamp[1]
        converged = np.abs(new_post - post).max() < tol
        post = new_post
        if converged:
            break
    return post, prior, conf


def _conf_idx(ann: Annotations) -> np.ndarray:
    """Flat index of conf[m, :, j] for each label, for bincount accumulation."""
    k = ann.n_classes
    return (ann.annotator_idx[:, None] * k + np.arange(k)[None, :]) * k + ann.label[:, None]  # (L, K)


def _m_step(ann, post, smoothing, diag_prior, one_coin):
    """Class prior and per-annotator confusion P(given j | true k) from posteriors."""
    k = ann.n_classes
    w = post[ann.item_idx]
    prior = post.sum(axis=0) + smoothing
    prior /= prior.sum()
    conf = np.bincount(_conf_idx(ann).ravel(), weights=w.ravel(), minlength=ann.n_annotators * k * k)
    conf = conf.reshape(ann.n_annotators, k, k) + smoothing + diag_prior * np.eye(k)
    if one_coin:
        acc = np.trace(conf, axis1=1, axis2=2) / conf.sum(axis=(1, 2))
        conf = np.broadcast_to(((1 - acc) / (k - 1))[:, None, None], conf.shape).copy()
        conf[:, np.arange(k), np.arange(k)] = acc[:, None]
    else:
        conf /= conf.sum(axis=2, keepdims=True)
    return prior, conf


def _e_step(ann, prior, conf, weights=None):
    """Posterior over the true class given all labels."""
    log_lik = np.log(conf).ravel()[_conf_idx(ann)]  # (L, K)
    if weights is not None:
        log_lik = log_lik * weights[ann.annotator_idx, None]
    log_post = np.log(prior) + np.column_stack(
        [np.bincount(ann.item_idx, weights=log_lik[:, c], minlength=ann.n_items) for c in range(ann.n_classes)]
    )
    log_post -= log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    return post / post.sum(axis=1, keepdims=True)


def _fit_against(ann, base, rows, smoothing, one_coin, max_iter, tol):
    """EM for each annotator's confusion against a fixed reference posterior
    ``base`` (N, K), using only labels where ``rows`` is True. The
    annotator's own label enters its item posterior (base * conf[:, label]),
    but the reference is never updated, so annotators can't vouch for each
    other. Returns (M, K, K)."""
    k = ann.n_classes
    i, m, j = ann.item_idx[rows], ann.annotator_idx[rows], ann.label[rows]
    flat = ((m[:, None] * k + np.arange(k)[None, :]) * k + j[:, None]).ravel()
    q = base[i]
    for _ in range(max_iter):
        conf = np.bincount(flat, weights=q.ravel(), minlength=ann.n_annotators * k * k)
        conf = conf.reshape(ann.n_annotators, k, k) + smoothing
        if one_coin:
            acc = np.trace(conf, axis1=1, axis2=2) / conf.sum(axis=(1, 2))
            conf = np.broadcast_to(((1 - acc) / (k - 1))[:, None, None], conf.shape).copy()
            conf[:, np.arange(k), np.arange(k)] = acc[:, None]
        else:
            conf /= conf.sum(axis=2, keepdims=True)
        new_q = base[i] * conf[m, :, j]
        new_q /= new_q.sum(axis=1, keepdims=True)
        converged = np.abs(new_q - q).max() < tol
        q = new_q
        if converged:
            break
    return conf


def anchored_dawid_skene(
    ann: Annotations,
    anchors: Sequence[Hashable] | None = None,
    gold: Mapping | pd.Series | None = None,
    families: Mapping[Hashable, Hashable] | None = None,
    smoothing: float = 0.5,
    diag_prior: float | str = "auto",
    one_coin: bool = False,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> AggregationResult:
    """Dawid-Skene anchored on human labels and/or gold items.

    Plain Dawid-Skene lets a high-volume judge define the consensus it is
    then scored against: on MT-Bench GPT-4 has 2,400 labels, the 65 humans
    ~44 each, and classic DS (``diag_prior=0``) puts GPT-4's agreement with
    its own consensus at 0.95 but with the humans at 0.69. Here judges
    can't grade themselves:

    1. Fit Dawid-Skene on the ``anchors`` only (default: annotators of kind
       ``"human"``), with ``gold`` items clamped to their known label. This
       gives the human confusion matrices and an anchor posterior on every
       human-labeled or gold item.
    2. Fit each other annotator's (judge's) confusion matrix by EM on the
       anchor items only, against the anchor posterior held fixed: the
       judge's own label enters its item posterior, but the human side is
       never re-estimated, so neither the judge nor other judges can move
       the reference. ``smoothing`` is the only prior. A judge's weight now
       reflects how well it matches the human-anchored truth.
    3. One E-step over all items combines anchors and judges; gold items
       stay clamped. The class prior comes from the anchor items.

    ``families`` (``{annotator: family}``, e.g. ``{"gpt-a": "openai",
    "gpt-b": "openai"}``) divides each listed annotator's log-likelihood by
    the number of annotators in its family, so judges sharing a base model
    count roughly as one vote instead of several independent ones (a
    composite-likelihood correction for correlated errors; see
    :func:`judgelab.dependence_check` to find such groups).

    ``diag_prior`` applies to the anchor fit in step 1 (``"auto"`` uses the
    anchors' own redundancy). ``est_accuracy`` in ``annotator_stats`` is the
    accuracy implied by each confusion matrix and the prior,
    ``sum_k prior_k * conf[k, k]``; ``n_anchor_labels`` is how many of the
    annotator's labels fell on anchor items.

    Assumes the human-labeled items are representative (e.g. a random
    sample); judge confusions are estimated only there.
    """
    anchors = list(ann.of_kind(HUMAN) if anchors is None and ann.kinds else (anchors or []))
    gold = pd.Series(dict(gold) if isinstance(gold, Mapping) else gold, dtype=object) if gold is not None else None
    if not anchors and (gold is None or gold.empty):
        raise ValueError("need anchor annotators (humans) or gold labels")
    n, k = ann.n_items, ann.n_classes
    gold_rows, gold_post = np.zeros(0, int), np.zeros((0, k))
    if gold is not None and len(gold):
        gold_rows = ann.items.get_indexer(gold.index)
        if (gold_rows < 0).any():
            raise KeyError(f"gold items not in annotations: {list(gold.index[gold_rows < 0][:5])}")
        unknown = set(gold) - set(ann.classes)
        if unknown:
            raise ValueError(f"gold labels not in classes: {sorted(map(str, unknown))}")
        gold_post = np.eye(k)[[ann.classes.index(g) for g in gold]]

    anchor_post = np.zeros((n, k))
    is_anchor_item = np.zeros(n, bool)
    is_anchor = ann.annotators.isin(anchors)
    conf = np.zeros((ann.n_annotators, k, k))
    if anchors:
        sub = ann.select(anchors)
        rows = ann.items.get_indexer(sub.items)
        in_sub = sub.items.get_indexer(ann.items[gold_rows])
        clamp = (in_sub[in_sub >= 0], gold_post[in_sub >= 0])
        post_h, _, conf_h = _em(sub, smoothing, _diag(sub, diag_prior), one_coin, max_iter, tol, clamp=clamp)
        anchor_post[rows], is_anchor_item[rows] = post_h, True
        conf[ann.annotators.get_indexer(sub.annotators)] = conf_h
    anchor_post[gold_rows], is_anchor_item[gold_rows] = gold_post, True

    on_anchor = is_anchor_item[ann.item_idx]
    judge_rows = on_anchor & ~is_anchor[ann.annotator_idx]
    conf[~is_anchor] = _fit_against(ann, anchor_post, judge_rows, smoothing, one_coin, max_iter, tol)[~is_anchor]
    n_anchor_labels = np.bincount(ann.annotator_idx, weights=on_anchor, minlength=ann.n_annotators)
    thin = [a for a, c, x in zip(ann.annotators, n_anchor_labels, is_anchor) if not x and c < 20]
    if thin:
        warnings.warn(f"judges with fewer than 20 labels on anchor items get near-flat confusions: {thin[:5]}", stacklevel=2)

    prior = anchor_post[is_anchor_item].sum(axis=0) + smoothing
    prior /= prior.sum()
    weights = None
    if families:
        sizes = pd.Series(families).value_counts()
        weights = np.array([1.0 / sizes[families[a]] if a in families else 1.0 for a in ann.annotators])
    post = _e_step(ann, prior, conf, weights)
    post[gold_rows] = gold_post

    codes = post.argmax(axis=1)
    result = _result("anchored_dawid_skene", ann, codes, post.max(axis=1), post)
    stats = result.annotator_stats
    stats.insert(1 if ann.kinds else 0, "est_accuracy", np.einsum("k,mkk->m", prior, conf))
    stats.insert(2 if ann.kinds else 1, "n_anchor_labels", n_anchor_labels.astype(int))
    result.confusion = ConfusionMatrices(ann, conf)
    result.prior = pd.Series(prior, index=ann.classes, name="prior")
    return result


def crowdlab(ann: Annotations, pred_probs: np.ndarray, **kwargs) -> AggregationResult:
    """cleanlab's CROWDLAB consensus, weighting a model against annotators.

    ``pred_probs`` must be (N, K), aligned to ``ann.items`` and
    ``ann.classes``, and out-of-sample (cross-validated, or from a judge that
    is not among the annotators). Otherwise annotator votes get counted twice.
    Extra kwargs go to ``cleanlab.multiannotator.get_label_quality_multiannotator``.

    cleanlab works on the dense N x M matrix, so this is for datasets with
    tens, not thousands, of annotators.
    """
    from cleanlab.multiannotator import get_label_quality_multiannotator

    pred_probs = np.asarray(pred_probs, dtype=float)
    if pred_probs.shape != (ann.n_items, ann.n_classes):
        raise ValueError(f"pred_probs shape {pred_probs.shape} != {(ann.n_items, ann.n_classes)}")
    if ann.n_annotators < 2:
        raise ValueError("CROWDLAB needs at least two annotators")

    out = get_label_quality_multiannotator(
        ann.to_frame(decode=False).reset_index(drop=True),
        pred_probs,
        verbose=kwargs.pop("verbose", False),
        **kwargs,
    )
    lq = out["label_quality"]
    codes = lq["consensus_label"].to_numpy(dtype=int)
    result = _result("crowdlab", ann, codes, lq["consensus_quality_score"].to_numpy(), None)
    # cleanlab returns annotator_stats sorted by quality; realign to our order.
    quality = out["annotator_stats"]["annotator_quality"].reindex(ann.annotators)
    result.annotator_stats.insert(1 if ann.kinds else 0, "crowdlab_quality", quality.to_numpy())
    return result


def _result(method, ann, codes, quality, posterior) -> AggregationResult:
    classes = np.asarray(ann.classes, dtype=object)
    return AggregationResult(
        method=method,
        annotations=ann,
        consensus=pd.Series(classes[codes], index=ann.items, name="consensus"),
        quality=pd.Series(quality, index=ann.items, name="quality"),
        annotator_stats=_annotator_stats(ann, codes),
        posterior=None if posterior is None else pd.DataFrame(posterior, index=ann.items, columns=ann.classes),
    )


def _annotator_stats(ann: Annotations, consensus_codes: np.ndarray) -> pd.DataFrame:
    m, n_per = ann.annotator_idx, ann.n_labels_per_annotator
    agree = (ann.label == consensus_codes[ann.item_idx]).astype(float)
    stats = pd.DataFrame(
        {
            "n_labels": n_per,
            "agreement_with_consensus": np.bincount(m, weights=agree, minlength=ann.n_annotators) / n_per,
            "agreement_with_others": _agreement_with_peers(ann, np.ones(ann.n_annotators, bool)),
        },
        index=ann.annotators,
    )
    if ann.kinds is not None:
        stats.insert(0, "kind", [ann.kinds[a] for a in ann.annotators])
        humans = np.array([ann.kinds[a] == HUMAN for a in ann.annotators])
        if humans.any():
            stats["agreement_with_humans"] = _agreement_with_peers(ann, humans)
    stats.index.name = "annotator"
    return stats


def _agreement_with_peers(ann: Annotations, peers: np.ndarray) -> np.ndarray:
    """For each annotator, how often its label matches the plurality vote of
    the *other* annotators in ``peers`` (leave-one-out, so its own vote can't
    inflate the score). Ties give fractional credit. NaN if no overlap."""
    i, m, j = ann.item_idx, ann.annotator_idx, ann.label
    rows = np.arange(len(j))
    others = ann.counts(annotators=peers)[i]  # (L, K)
    others[rows, j] -= peers[m]  # remove own vote if the annotator is a peer
    has_others = others.sum(axis=1) > 0
    top = others == others.max(axis=1, keepdims=True)
    credit = np.where(has_others, top[rows, j] / top.sum(axis=1), 0.0)
    num = np.bincount(m, weights=credit, minlength=ann.n_annotators)
    den = np.bincount(m, weights=has_others, minlength=ann.n_annotators)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)
