"""Synthetic annotations with known ground truth, for tests and sanity checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AnnotatorSpec:
    """How a simulated annotator labels.

    ``confusion[k]`` is P(given label | true class k). Build symmetric
    annotators with :meth:`accurate`, or lenient/harsh judges with :meth:`biased`.
    """

    confusion: np.ndarray
    coverage: float = 1.0
    kind: str = "llm"

    @classmethod
    def accurate(cls, accuracy: float, n_classes: int, **kw) -> AnnotatorSpec:
        off = (1 - accuracy) / (n_classes - 1)
        return cls(np.full((n_classes, n_classes), off) + np.eye(n_classes) * (accuracy - off), **kw)

    @classmethod
    def biased(cls, accuracy: float, n_classes: int, toward: int, rate: float, **kw) -> AnnotatorSpec:
        """Like ``accurate``, but on items whose true class isn't ``toward``,
        says ``toward`` with probability ``rate`` (e.g. a lenient judge)."""
        conf = cls.accurate(accuracy, n_classes).confusion
        for k in range(n_classes):
            if k != toward:
                conf[k] *= 1 - rate
                conf[k, toward] += rate
        return cls(conf, **kw)


def simulate(
    n_items: int,
    classes: Sequence,
    annotators: Mapping[str, AnnotatorSpec],
    prior: Sequence[float] | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    """Returns (long-format labels, true label per item, annotator kinds).

    Each item is guaranteed at least one label.
    """
    rng = np.random.default_rng(seed)
    k = len(classes)
    truth = rng.choice(k, size=n_items, p=prior)
    names = list(annotators)
    covered = np.column_stack([rng.random(n_items) < annotators[a].coverage for a in names])
    for i in np.flatnonzero(~covered.any(axis=1)):
        covered[i, rng.integers(len(names))] = True

    rows = []
    for j, a in enumerate(names):
        conf = annotators[a].confusion
        for i in np.flatnonzero(covered[:, j]):
            rows.append((f"item{i}", a, classes[rng.choice(k, p=conf[truth[i]])]))
    labels = pd.DataFrame(rows, columns=["item_id", "annotator", "label"])
    truth_s = pd.Series([classes[t] for t in truth], index=[f"item{i}" for i in range(n_items)], name="truth")
    return labels, truth_s, {a: annotators[a].kind for a in names}
