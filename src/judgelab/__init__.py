"""Aggregate and audit labels from LLM judges and human annotators."""

from judgelab import calibrate, pairwise, pred_probs
from judgelab.aggregate import (
    AggregationResult,
    anchored_dawid_skene,
    auto_diag_prior,
    crowdlab,
    dawid_skene,
    majority_vote,
)
from judgelab.agreement import (
    EffectiveJudges,
    dependence_check,
    effective_judges,
    human_reference,
    krippendorff_alpha,
    pairwise_agreement,
)
from judgelab.annotations import HUMAN, LLM, Annotations
from judgelab.calibrate import alt_test, ppi_mean, rogan_gladen
from judgelab.pairwise import order_consistency, swapped_annotations, upset_agreement

__all__ = [
    "HUMAN",
    "LLM",
    "AggregationResult",
    "EffectiveJudges",
    "Annotations",
    "alt_test",
    "anchored_dawid_skene",
    "auto_diag_prior",
    "calibrate",
    "crowdlab",
    "dawid_skene",
    "dependence_check",
    "effective_judges",
    "human_reference",
    "krippendorff_alpha",
    "majority_vote",
    "order_consistency",
    "pairwise",
    "pairwise_agreement",
    "ppi_mean",
    "pred_probs",
    "rogan_gladen",
    "swapped_annotations",
    "upset_agreement",
]
