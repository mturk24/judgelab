"""Turn multiple noisy labels per item into one consensus label.

Three methods, all returning an :class:`AggregationResult`:

- :func:`majority_vote` -- baseline; every annotator counts equally.
- :func:`dawid_skene` -- needs no model. Learns a confusion matrix per
  annotator by EM, so a judge that is lenient on one class is down-weighted
  only for that class.
- :func:`crowdlab` -- cleanlab's CROWDLAB. Needs out-of-sample ``pred_probs``
  from a model that is *not* one of the annotators (see
  :mod:`judgelab.pred_probs`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from judgelab.annotations import HUMAN, Annotations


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
    confusion: dict[object, pd.DataFrame] = field(default_factory=dict)
    """Estimated P(given label | true class) per annotator (Dawid-Skene only)."""

    def flagged(self, threshold: float = 0.6) -> pd.DataFrame:
        """Items whose consensus quality is below ``threshold``, worst first,
        alongside every label they received."""
        low = self.quality[self.quality < threshold].sort_values()
        labels = self.annotations.to_frame().loc[low.index]
        return pd.concat(
            [self.consensus.loc[low.index].rename("consensus"), low.rename("quality"), labels],
            axis=1,
        )

    def summary(self) -> pd.DataFrame:
        """Per-item table: consensus, quality, number of labels."""
        n_labels = pd.Series(self.annotations.mask.sum(axis=1), index=self.annotations.items)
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
    max_iter: int = 200,
    tol: float = 1e-6,
) -> AggregationResult:
    """Dawid & Skene (1979) EM, initialised from majority vote.

    ``smoothing`` is a Dirichlet pseudocount added to every confusion-matrix
    cell so annotators with few labels don't get degenerate 0/1 estimates.
    """
    onehot = ann.onehot()  # (N, M, K)
    counts = onehot.sum(axis=1)
    post = counts / counts.sum(axis=1, keepdims=True)

    for _ in range(max_iter):
        # M-step: class prior and per-annotator confusion P(given j | true k).
        prior = post.sum(axis=0) + smoothing
        prior /= prior.sum()
        conf = np.einsum("ik,imj->mkj", post, onehot) + smoothing
        conf /= conf.sum(axis=2, keepdims=True)

        # E-step: posterior over true class given all labels.
        log_post = np.log(prior) + np.einsum("imj,mkj->ik", onehot, np.log(conf))
        log_post -= log_post.max(axis=1, keepdims=True)
        new_post = np.exp(log_post)
        new_post /= new_post.sum(axis=1, keepdims=True)

        converged = np.abs(new_post - post).max() < tol
        post = new_post
        if converged:
            break

    codes = post.argmax(axis=1)
    result = _result("dawid_skene", ann, codes, post.max(axis=1), post)

    # Expected accuracy of each annotator on the items they labeled.
    hit = np.einsum("imk,ik->im", onehot, post)
    est_acc = hit.sum(axis=0) / ann.mask.sum(axis=0)
    result.annotator_stats.insert(1, "est_accuracy", est_acc)
    result.confusion = {
        a: pd.DataFrame(conf[m], index=pd.Index(ann.classes, name="true"), columns=pd.Index(ann.classes, name="given"))
        for m, a in enumerate(ann.annotators)
    }
    return result


def crowdlab(ann: Annotations, pred_probs: np.ndarray, **kwargs) -> AggregationResult:
    """cleanlab's CROWDLAB consensus, weighting a model against annotators.

    ``pred_probs`` must be (N, K), aligned to ``ann.items`` and
    ``ann.classes``, and out-of-sample (cross-validated, or from a judge that
    is not among the annotators). Otherwise annotator votes get counted twice.
    Extra kwargs go to ``cleanlab.multiannotator.get_label_quality_multiannotator``.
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
    result.annotator_stats.insert(1, "crowdlab_quality", quality.to_numpy())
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
    mask = ann.mask
    agree = (ann.codes == consensus_codes[:, None]) & mask
    stats = pd.DataFrame(
        {
            "n_labels": mask.sum(axis=0),
            "agreement_with_consensus": agree.sum(axis=0) / mask.sum(axis=0),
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
    onehot = ann.onehot()
    peer_counts = onehot[:, peers, :].sum(axis=1)  # (N, K)
    out = np.full(ann.n_annotators, np.nan)
    for m in range(ann.n_annotators):
        own = onehot[:, m, :]
        others = peer_counts - own if peers[m] else peer_counts
        rows = own.any(axis=1) & others.any(axis=1)
        if not rows.any():
            continue
        top = others[rows] == others[rows].max(axis=1, keepdims=True)
        credit = (top & own[rows].astype(bool)).any(axis=1) / top.sum(axis=1)
        out[m] = credit.mean()
    return out
