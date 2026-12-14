"""Container for sparse item x annotator labels."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

HUMAN = "human"
LLM = "llm"


@dataclass(frozen=True)
class Annotations:
    """Labels from M annotators (humans and/or LLM judges) on N items.

    Stored sparsely as one entry per label: ``item_idx[l]`` and
    ``annotator_idx[l]`` index into ``items`` / ``annotators``, and
    ``label[l]`` indexes into ``classes``. Crowdsourcing data is usually
    very sparse (thousands of workers, a handful of labels per item), so
    nothing here materializes the N x M matrix unless you ask for it with
    :attr:`codes` or :meth:`to_frame`. Build one with :meth:`from_long` or
    :meth:`from_wide`.
    """

    item_idx: np.ndarray
    annotator_idx: np.ndarray
    label: np.ndarray
    items: pd.Index
    annotators: pd.Index
    classes: list
    kinds: dict[Hashable, str] | None = None

    def __post_init__(self) -> None:
        if not (len(self.item_idx) == len(self.annotator_idx) == len(self.label)):
            raise ValueError("item_idx, annotator_idx and label must have equal length")
        if (unlabeled := self.n_labels_per_item == 0).any():
            raise ValueError(f"{unlabeled.sum()} items have no labels, e.g. {list(self.items[unlabeled][:3])}")
        if (idle := self.n_labels_per_annotator == 0).any():
            raise ValueError(f"annotators with no labels: {list(self.annotators[idle][:10])}")
        if self.kinds is not None:
            missing = set(self.annotators) - set(self.kinds)
            if missing:
                raise ValueError(f"kinds is missing annotators: {sorted(map(str, missing))[:10]}")

    @classmethod
    def from_long(
        cls,
        df: pd.DataFrame,
        item_col: str = "item_id",
        annotator_col: str = "annotator",
        label_col: str = "label",
        classes: Sequence | None = None,
        kinds: Mapping[Hashable, str] | None = None,
        duplicates: str = "raise",
    ) -> Annotations:
        """One row per (item, annotator, label), e.g. a log of judge calls.

        ``classes`` fixes the label order (pass it for ordinal rubrics like
        1-5); otherwise the sorted unique labels are used. ``kinds`` maps each
        annotator to ``"human"`` or ``"llm"``. Rows with a missing label are
        ignored. If an annotator labeled the same item more than once,
        ``duplicates`` says whether to ``"raise"`` or keep the ``"first"`` or
        ``"last"`` row.
        """
        df = df[[item_col, annotator_col, label_col]].dropna(subset=[label_col])
        if duplicates not in ("raise", "first", "last"):
            raise ValueError(f"duplicates must be 'raise', 'first' or 'last', not {duplicates!r}")
        dupes = df.duplicated([item_col, annotator_col], keep=duplicates if duplicates != "raise" else "first")
        if duplicates != "raise":
            df = df[~dupes]
        elif dupes.any():
            first = df.loc[dupes, [item_col, annotator_col]].iloc[0].tolist()
            raise ValueError(f"{dupes.sum()} duplicate (item, annotator) rows, e.g. {first}")
        values = pd.unique(df[label_col])
        if classes is None:
            classes = sorted(values)
        else:
            unknown = set(values) - set(classes)
            if unknown:
                raise ValueError(f"labels not in classes: {sorted(map(str, unknown))}")
        item_idx, items = pd.factorize(df[item_col], sort=True)
        annotator_idx, annotators = pd.factorize(df[annotator_col], sort=True)
        label = pd.Categorical(df[label_col], categories=list(classes)).codes
        return cls(
            item_idx=item_idx.astype(np.int64),
            annotator_idx=annotator_idx.astype(np.int64),
            label=label.astype(np.int64),
            items=items,
            annotators=annotators,
            classes=list(classes),
            kinds=dict(kinds) if kinds is not None else None,
        )

    @classmethod
    def from_wide(
        cls,
        wide: pd.DataFrame,
        classes: Sequence | None = None,
        kinds: Mapping[Hashable, str] | None = None,
    ) -> Annotations:
        """Rows are items, columns are annotators, NaN/None where unlabeled."""
        long =wide.rename_axis(index="item_id", columns="annotator").reset_index().melt(
            id_vars="item_id", var_name="annotator", value_name="label"
        )
        return cls.from_long(long, classes=classes, kinds=kinds)

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_annotators(self) -> int:
        return len(self.annotators)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def n_labels(self) -> int:
        return len(self.label)

    @cached_property
    def n_labels_per_item(self) -> np.ndarray:
        return np.bincount(self.item_idx, minlength=self.n_items)

    @cached_property
    def n_labels_per_annotator(self) -> np.ndarray:
        return np.bincount(self.annotator_idx, minlength=self.n_annotators)

    def counts(self, annotators: np.ndarray | None = None) -> np.ndarray:
        """(N, K) number of votes per class for each item, optionally only
        from annotators where the boolean mask ``annotators`` is True."""
        keep = slice(None) if annotators is None else annotators[self.annotator_idx]
        flat = self.item_idx[keep] * self.n_classes + self.label[keep]
        return np.bincount(flat, minlength=self.n_items * self.n_classes).reshape(self.n_items, self.n_classes).astype(float)

    @cached_property
    def codes(self) -> np.ndarray:
        """Dense (N, M) float matrix of class indices, NaN where unlabeled.
        Only for small datasets."""
        out = np.full((self.n_items, self.n_annotators), np.nan)
        out[self.item_idx, self.annotator_idx] = self.label
        return out

    def select(self, annotators: Sequence[Hashable]) -> Annotations:
        """Restrict to a subset of annotators (items left unlabeled are dropped)."""
        cols = self.annotators.get_indexer(annotators)
        if (cols < 0).any():
            raise KeyError(f"unknown annotators: {[a for a, c in zip(annotators, cols) if c < 0]}")
        return self._subset(np.isin(self.annotator_idx, cols))

    def select_items(self, items: Sequence[Hashable]) -> Annotations:
        """Restrict to a subset of items (annotators left idle are dropped)."""
        rows = self.items.get_indexer(items)
        if (rows < 0).any():
            raise KeyError("unknown items")
        return self._subset(np.isin(self.item_idx, rows))

    def _subset(self, keep: np.ndarray) -> Annotations:
        item_idx, items = pd.factorize(self.items[self.item_idx[keep]], sort=True)
        annotator_idx, annotators = pd.factorize(self.annotators[self.annotator_idx[keep]], sort=True)
        return Annotations(
            item_idx=item_idx.astype(np.int64),
            annotator_idx=annotator_idx.astype(np.int64),
            label=self.label[keep],
            items=items,
            annotators=annotators,
            classes=self.classes,
            kinds={a: self.kinds[a] for a in annotators} if self.kinds else None,
        )

    def of_kind(self, kind: str) -> list:
        if self.kinds is None:
            raise ValueError("annotator kinds were not provided")
        return [a for a in self.annotators if self.kinds[a] == kind]

    def to_long(self, decode: bool = True) -> pd.DataFrame:
        classes = np.asarray(self.classes, dtype=object)
        return pd.DataFrame(
            {
                "item_id": self.items[self.item_idx],
                "annotator": self.annotators[self.annotator_idx],
                "label": classes[self.label] if decode else self.label,
            }
        )

    def to_frame(self, decode: bool = True, items: Sequence[Hashable] | None = None) -> pd.DataFrame:
        """Wide DataFrame of labels (or integer codes if ``decode=False``),
        optionally only for some ``items``. Only annotators who labeled at
        least one of those items get a column."""
        long = self.to_long(decode)
        if items is not None:
            long = long[long["item_id"].isin(items)]
        wide = long.pivot(index="item_id", columns="annotator", values="label")
        if items is None:
            wide = wide.reindex(index=self.items, columns=self.annotators)
        else:
            wide = wide.reindex(index=pd.Index(items))
        wide.index.name, wide.columns.name = None, None
        return wide
