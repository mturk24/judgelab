"""Container for item x annotator label matrices with missing entries."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

HUMAN = "human"
LLM = "llm"


@dataclass(frozen=True)
class Annotations:
    """Labels from M annotators (humans and/or LLM judges) on N items.

    ``codes`` is an (N, M) float array: ``codes[i, j]`` is the index into
    ``classes`` of the label annotator j gave item i, or NaN if j did not
    label i. Build one with :meth:`from_long` or :meth:`from_wide`.
    """

    codes: np.ndarray
    items: pd.Index
    annotators: pd.Index
    classes: list
    kinds: dict[Hashable, str] | None = None

    def __post_init__(self) -> None:
        n, m = self.codes.shape
        if n != len(self.items) or m != len(self.annotators):
            raise ValueError("codes shape does not match items/annotators")
        mask = self.mask
        if (unlabeled := ~mask.any(axis=1)).any():
            raise ValueError(f"{unlabeled.sum()} items have no labels, e.g. {list(self.items[unlabeled][:3])}")
        if (idle := ~mask.any(axis=0)).any():
            raise ValueError(f"annotators with no labels: {list(self.annotators[idle])}")
        if self.kinds is not None:
            missing = set(self.annotators) - set(self.kinds)
            if missing:
                raise ValueError(f"kinds is missing annotators: {sorted(map(str, missing))}")

    @classmethod
    def from_long(
        cls,
        df: pd.DataFrame,
        item_col: str = "item_id",
        annotator_col: str = "annotator",
        label_col: str = "label",
        classes: Sequence | None = None,
        kinds: Mapping[Hashable, str] | None = None,
    ) -> Annotations:
        """One row per (item, annotator, label), e.g. a log of judge calls.

        ``classes`` fixes the label order (pass it for ordinal rubrics like
        1-5); otherwise the sorted unique labels are used. ``kinds`` maps each
        annotator to ``"human"`` or ``"llm"``.
        """
        dupes = df.duplicated([item_col, annotator_col])
        if dupes.any():
            first = df.loc[dupes, [item_col, annotator_col]].iloc[0].tolist()
            raise ValueError(f"{dupes.sum()} duplicate (item, annotator) rows, e.g. {first}")
        wide = df.pivot(index=item_col, columns=annotator_col, values=label_col)
        return cls.from_wide(wide, classes=classes, kinds=kinds)

    @classmethod
    def from_wide(
        cls,
        wide: pd.DataFrame,
        classes: Sequence | None = None,
        kinds: Mapping[Hashable, str] | None = None,
    ) -> Annotations:
        """Rows are items, columns are annotators, NaN/None where unlabeled."""
        values = [v for v in pd.unique(wide.to_numpy().ravel()) if not pd.isna(v)]
        if classes is None:
            classes = sorted(values)
        else:
            unknown = set(values) - set(classes)
            if unknown:
                raise ValueError(f"labels not in classes: {sorted(map(str, unknown))}")
        index = {c: k for k, c in enumerate(classes)}
        codes = wide.apply(lambda col: col.map(index)).to_numpy(dtype=float)
        return cls(
            codes=codes,
            items=wide.index,
            annotators=wide.columns,
            classes=list(classes),
            kinds=dict(kinds) if kinds is not None else None,
        )

    @property
    def n_items(self) -> int:
        return self.codes.shape[0]

    @property
    def n_annotators(self) -> int:
        return self.codes.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def mask(self) -> np.ndarray:
        """(N, M) bool, True where a label exists."""
        return ~np.isnan(self.codes)

    def onehot(self) -> np.ndarray:
        """(N, M, K) one-hot labels; all-zero rows where unlabeled."""
        out = np.zeros((*self.codes.shape, self.n_classes))
        i, j = np.nonzero(self.mask)
        out[i, j, self.codes[i, j].astype(int)] = 1.0
        return out

    def counts(self) -> np.ndarray:
        """(N, K) number of votes per class for each item."""
        return self.onehot().sum(axis=1)

    def select(self, annotators: Sequence[Hashable]) -> Annotations:
        """Restrict to a subset of annotators (items left unlabeled are dropped)."""
        cols = self.annotators.get_indexer(annotators)
        if (cols < 0).any():
            raise KeyError(f"unknown annotators: {[a for a, c in zip(annotators, cols) if c < 0]}")
        codes = self.codes[:, cols]
        keep = ~np.isnan(codes).all(axis=1)
        return Annotations(
            codes=codes[keep],
            items=self.items[keep],
            annotators=self.annotators[cols],
            classes=self.classes,
            kinds={a: self.kinds[a] for a in annotators} if self.kinds else None,
        )

    def of_kind(self, kind: str) -> list:
        if self.kinds is None:
            raise ValueError("annotator kinds were not provided")
        return [a for a in self.annotators if self.kinds[a] == kind]

    def to_frame(self, decode: bool = True) -> pd.DataFrame:
        """Wide DataFrame of labels (or integer codes if ``decode=False``)."""
        df = pd.DataFrame(self.codes, index=self.items, columns=self.annotators)
        if not decode:
            return df
        classes = np.asarray(self.classes, dtype=object)
        return df.apply(lambda col: col.map(lambda v: classes[int(v)] if v == v else None))
