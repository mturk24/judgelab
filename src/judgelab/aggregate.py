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
from collections.abc import Iterator, Mapping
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
    diag_prior: float = 0.0,
    one_coin: bool = False,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> AggregationResult:
    """Dawid & Skene (1979) EM, initialised from majority vote.

    ``smoothing`` is a Dirichlet pseudocount added to every confusion-matrix
    cell so annotators with few labels don't get degenerate 0/1 estimates.
    ``diag_prior`` adds extra pseudocounts on the diagonal, encoding "annotators
    are probably better than chance"; it keeps sparse annotators' labels from
    being reinterpreted as a different class.

    ``one_coin=True`` fits one accuracy per annotator instead of a full
    K x K confusion matrix (errors spread evenly over the other classes).
    Far fewer parameters, so it is the safer choice when annotators have
    only tens of labels each.

    Dawid-Skene needs redundancy: with only 1-2 labels per item it can
    converge to a degenerate solution (a class collapses, labels get
    swapped) and do worse than majority vote. A warning is raised when a
    class's estimated prevalence falls below a third of its share of the raw
    votes; try ``diag_prior`` (2-10) or use :func:`majority_vote`.
    """
    i, m, j = ann.item_idx, ann.annotator_idx, ann.label
    n, k = ann.n_items, ann.n_classes
    counts = ann.counts()
    post = counts / counts.sum(axis=1, keepdims=True)
    # Flat index of conf[m, :, j] for each label, for bincount accumulation.
    conf_idx = (m[:, None] * k + np.arange(k)[None, :]) * k + j[:, None]  # (L, K)

    for _ in range(max_iter):
        # M-step: class prior and per-annotator confusion P(given j | true k).
        prior = post.sum(axis=0) + smoothing
        prior /= prior.sum()
        conf = np.bincount(conf_idx.ravel(), weights=post[i].ravel(), minlength=ann.n_annotators * k * k)
        conf = conf.reshape(ann.n_annotators, k, k) + smoothing + diag_prior * np.eye(k)
        if one_coin:
            correct = np.trace(conf, axis1=1, axis2=2)
            acc = correct / conf.sum(axis=(1, 2))
            conf = np.broadcast_to(((1 - acc) / (k - 1))[:, None, None], conf.shape).copy()
            conf[:, np.arange(k), np.arange(k)] = acc[:, None]
        else:
            conf /= conf.sum(axis=2, keepdims=True)

        # E-step: posterior over true class given all labels.
        log_lik = np.log(conf).ravel()[conf_idx]  # (L, K)
        log_post = np.log(prior) + np.column_stack(
            [np.bincount(i, weights=log_lik[:, c], minlength=n) for c in range(k)]
        )
        log_post -= log_post.max(axis=1, keepdims=True)
        new_post = np.exp(log_post)
        new_post /= new_post.sum(axis=1, keepdims=True)

        converged = np.abs(new_post - post).max() < tol
        post = new_post
        if converged:
            break

    vote_share = counts.sum(axis=0) / counts.sum()
    collapsed = [c for c, p, v in zip(ann.classes, prior, vote_share) if p < v / 3]
    if collapsed:
        warnings.warn(
            f"Dawid-Skene collapsed class(es) {collapsed}: estimated prevalence "
            f"{[round(float(p), 3) for p, v in zip(prior, vote_share) if p < v / 3]} vs raw vote share "
            f"{[round(float(v), 3) for p, v in zip(prior, vote_share) if p < v / 3]}. This usually means too few "
            "labels per item; try diag_prior=2..10 or majority_vote.",
            stacklevel=2,
        )

    codes = post.argmax(axis=1)
    result = _result("dawid_skene", ann, codes, post.max(axis=1), post)

    # Expected accuracy of each annotator on the items they labeled.
    est_acc = np.bincount(m, weights=post[i, j], minlength=ann.n_annotators) / ann.n_labels_per_annotator
    result.annotator_stats.insert(1 if ann.kinds else 0, "est_accuracy", est_acc)
    result.confusion = ConfusionMatrices(ann, conf)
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
