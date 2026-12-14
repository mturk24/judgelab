"""Human-anchored estimates from an LLM judge plus a small human-labeled set.

The realistic regime: a judge scores every item, humans label 5-15% of
them. These functions use the human subset to correct the judge instead of
trusting it blindly.

- :func:`rogan_gladen` -- bias-corrected pass rate (prevalence) from the
  judge's sensitivity and specificity on the human-labeled calibration set.
- :func:`ppi_mean` -- prediction-powered inference (PPI / PPI++) for the
  mean of any binary or numeric metric.
- :func:`alt_test` -- the Alternative Annotator Test: can the judge replace
  the human annotators?
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from judgelab.annotations import HUMAN, Annotations


@dataclass
class Estimate:
    """A point estimate with a (1 - alpha) confidence interval."""

    estimate: float
    ci_low: float
    ci_high: float
    naive: float
    """The judge-only estimate the correction starts from."""
    method: str
    details: dict = field(default_factory=dict)


def _z(alpha: float) -> float:
    return float(stats.norm.ppf(1 - alpha / 2))


def _binary(x, name: str) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == bool:
        return x.astype(float)
    if not np.isin(x, [0, 1]).all():
        raise ValueError(f"{name} must be binary (0/1 or bool)")
    return x.astype(float)


def rogan_gladen(judge, judge_cal, human_cal, alpha: float = 0.05) -> Estimate:
    """Bias-corrected prevalence (e.g. pass rate) from an imperfect binary judge.

    ``judge`` holds the judge's 0/1 verdicts on the n test items.
    ``judge_cal`` and ``human_cal`` are paired 0/1 verdicts on a separate
    human-labeled calibration set. With apparent rate p, sensitivity
    q1 = P(judge=1 | human=1) and specificity q0 = P(judge=0 | human=0), the
    Rogan & Gladen (1978) estimator is ``(p + q0 - 1) / (q0 + q1 - 1)``,
    clipped to [0, 1].

    The interval is Lang & Reiczigel's (2014) adjusted Wald interval, as
    written in Lee et al. (2025, arXiv:2511.21140, Eqs. 8-12): add z^2/2
    successes and failures to p and one of each to q0 and q1, take the
    delta-method variance (which counts the test-set *and* calibration-set
    uncertainty), shift the center by d-theta, and truncate to [0, 1].
    Undefined when the judge is no better than chance (q0 + q1 <= 1).
    """
    judge, judge_cal, human_cal = _binary(judge, "judge"), _binary(judge_cal, "judge_cal"), _binary(human_cal, "human_cal")
    if len(judge_cal) != len(human_cal):
        raise ValueError("judge_cal and human_cal must be paired (same length)")
    n, pos = len(judge), human_cal == 1
    m1, m0 = int(pos.sum()), int((~pos).sum())
    if n == 0 or m0 == 0 or m1 == 0:
        raise ValueError("need test items and calibration items with both human labels (0 and 1)")
    p, q1, q0 = judge.mean(), judge_cal[pos].mean(), 1 - judge_cal[~pos].mean()
    if q0 + q1 <= 1:
        raise ValueError(f"judge is no better than chance on the calibration set (sensitivity {q1:.3f} + specificity {q0:.3f} <= 1)")
    theta = float(np.clip((p + q0 - 1) / (q0 + q1 - 1), 0, 1))

    z = _z(alpha)
    n_t, m0_t, m1_t = n + z**2, m0 + 2, m1 + 2
    p_t = (n * p + z**2 / 2) / n_t
    q0_t, q1_t = (m0 * q0 + 1) / m0_t, (m1 * q1 + 1) / m1_t
    denom = q0_t + q1_t - 1
    if denom <= 0:
        raise ValueError("adjusted sensitivity + specificity <= 1; the calibration set is too small")
    th = (p_t + q0_t - 1) / denom
    v0, v1 = q0_t * (1 - q0_t) / m0_t, q1_t * (1 - q1_t) / m1_t
    shift = 2 * z**2 * (-(1 - th) * v0 + th * v1)
    se = np.sqrt((p_t * (1 - p_t) / n_t + (1 - th) ** 2 * v0 + th**2 * v1) / denom**2)
    center = th + shift
    return Estimate(
        estimate=theta,
        ci_low=float(np.clip(center - z * se, 0, 1)),
        ci_high=float(np.clip(center + z * se, 0, 1)),
        naive=float(p),
        method="rogan_gladen",
        details={"sensitivity": float(q1), "specificity": float(q0), "n": n, "m0": m0, "m1": m1, "se": float(se)},
    )


def ppi_mean(y, yhat, yhat_unlabeled, alpha: float = 0.05, lam: float | None = None) -> Estimate:
    """Prediction-powered estimate of a metric's mean (binary or numeric).

    ``y`` and ``yhat`` are the human and judge values on the n human-labeled
    items; ``yhat_unlabeled`` is the judge on the N items *without* human
    labels. The estimator (Angelopoulos et al., 2023, "Prediction-powered
    inference"; the lambda-weighted form is PPI++, Angelopoulos, Duchi & Zrnic,
    2023, used for evaluation by Boyeau et al., 2025, "AutoEval Done Right") is::

        theta = lam * mean(yhat_unlabeled) + mean(y - lam * yhat)
        var   = lam^2 * Var(yhat) / N + Var(y - lam * yhat) / n

    with a normal (1 - alpha) interval. ``lam=1`` is plain PPI, ``lam=0`` the
    human-only mean. ``lam=None`` (default) is PPI++'s power-tuned
    ``lam = Cov(y, yhat) / ((1 + n / N) * Var(yhat))``, which minimizes the
    variance above, so the interval is never (asymptotically) wider than the
    human-only one; a useless judge gets lam near 0. Var(yhat) is pooled over
    labeled and unlabeled judge outputs; lam is not clipped.
    """
    y, yhat, yu = (np.asarray(a, dtype=float) for a in (y, yhat, yhat_unlabeled))
    n, big_n = len(y), len(yu)
    if len(yhat) != n:
        raise ValueError("y and yhat must be paired (same length)")
    if n < 2 or big_n < 2:
        raise ValueError("need at least 2 labeled and 2 unlabeled items")
    tuned = lam is None
    if tuned:
        var_f = np.var(np.concatenate([yhat, yu]), ddof=1)
        lam = 0.0 if var_f == 0 else float(np.cov(y, yhat)[0, 1] / ((1 + n / big_n) * var_f))
    rect = y - lam * yhat
    theta = float(lam * yu.mean() + rect.mean())
    se = float(np.sqrt(lam**2 * np.var(yu, ddof=1) / big_n + np.var(rect, ddof=1) / n))
    z = _z(alpha)
    return Estimate(
        estimate=theta,
        ci_low=theta - z * se,
        ci_high=theta + z * se,
        naive=float(np.concatenate([yhat, yu]).mean()),
        method="ppi++" if tuned else "ppi",
        details={"lam": float(lam), "se": se, "n": n, "N": big_n, "human_only": float(y.mean())},
    )


@dataclass
class AltTestResult:
    winning_rate: float
    """Share of humans the judge significantly beats (after FDR control)."""
    passed: bool
    """``winning_rate >= 0.5``: the judge can replace the annotators."""
    advantage_prob: float
    """Mean over humans of rho_f: how often the judge aligns with the others
    at least as well as the excluded human. Use it to rank judges."""
    per_annotator: pd.DataFrame
    epsilon: float
    q: float


def benjamini_yekutieli(p_values, q: float = 0.05) -> np.ndarray:
    """Boolean rejections under Benjamini-Yekutieli FDR control (valid
    under arbitrary dependence): reject the k smallest p-values, k the
    largest i with ``p_(i) <= i * q / (m * sum_{j<=m} 1/j)``."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thresh = np.arange(1, m + 1) * q / (m * np.sum(1.0 / np.arange(1, m + 1)))
    below = np.flatnonzero(p[order] <= thresh)
    reject = np.zeros(m, bool)
    if len(below):
        reject[order[: below[-1] + 1]] = True
    return reject


def alt_test(
    ann: Annotations,
    judge: Hashable,
    humans: Sequence[Hashable] | None = None,
    epsilon: float = 0.2,
    q: float = 0.05,
    scoring: str = "accuracy",
    min_instances: int = 30,
) -> AltTestResult:
    """Alternative Annotator Test (Calderon, Reichart & Dror, ACL 2025,
    arXiv:2501.10970): can the LLM ``judge`` replace the human annotators?

    For each human j, on the items j labeled (that the judge and at least one
    other human also labeled), score the judge and j against the remaining
    humans: ``scoring="accuracy"`` is the share of the others it matches,
    ``"neg_rmse"`` minus the RMSE to them (classes must be numeric). With
    W_f = [S(judge) >= S(j)] and W_h = [S(j) >= S(judge)] (ties count for
    both), rho_f and rho_h are their means, and a one-sided paired t-test of
    ``H0: rho_f <= rho_h - epsilon`` uses ``d = W_h - W_f``,
    ``t = (mean(d) - epsilon) / (sd(d) / sqrt(n))``. The p-values are
    corrected with Benjamini-Yekutieli at level ``q``; the winning rate is the
    share of rejected nulls and the judge passes at >= 0.5.

    The paper suggests epsilon 0.2 for experts, 0.15 for skilled annotators,
    0.1 for crowd workers (lower when humans agree poorly). Simplifications:
    humans with fewer than ``min_instances`` usable items are dropped
    (reported with ``n < min_instances`` and a warning) rather than tested
    with the Wilcoxon signed-rank test the paper recommends below 30, and
    the annotator-quality-weighted variants are not implemented.
    """
    if scoring not in ("accuracy", "neg_rmse"):
        raise ValueError("scoring must be 'accuracy' or 'neg_rmse'")
    if humans is None:
        humans = ann.of_kind(HUMAN) if ann.kinds else [a for a in ann.annotators if a != judge]
    humans = list(humans)
    if judge in humans:
        raise ValueError("the judge cannot also be one of the humans")
    if len(humans) < 3:
        warnings.warn("Alt-Test is unreliable with fewer than 3 human annotators", stacklevel=2)

    values = np.asarray(ann.classes, dtype=float) if scoring == "neg_rmse" else None
    codes = ann.select([judge, *humans]).to_frame(decode=False)
    f, h = codes[judge].to_numpy(), codes[humans].to_numpy()

    def score(x, others):  # x: (n,), others: (n, H) with NaN where unlabeled
        n_o = (~np.isnan(others)).sum(axis=1)
        if scoring == "accuracy":
            return (others == x[:, None]).sum(axis=1) / n_o
        diff = np.where(np.isnan(others), 0.0, values[np.nan_to_num(others).astype(int)] - values[x.astype(int)][:, None])
        return -np.sqrt((diff**2).sum(axis=1) / n_o)

    rows = []
    for col, name in enumerate(humans):
        others = np.delete(h, col, axis=1)
        use = ~np.isnan(h[:, col]) & ~np.isnan(f) & (~np.isnan(others)).any(axis=1)
        n = int(use.sum())
        row = {"human": name, "n": n, "rho_f": np.nan, "rho_h": np.nan, "t": np.nan, "p_value": np.nan}
        if n >= max(min_instances, 2):
            s_f, s_h = score(f[use], others[use]), score(h[use, col], others[use])
            w_f, w_h = (s_f >= s_h).astype(float), (s_h >= s_f).astype(float)
            d = w_h - w_f
            sd = d.std(ddof=1)
            if sd > 0:
                t = (d.mean() - epsilon) / (sd / np.sqrt(n))
                p = float(stats.t.cdf(t, df=n - 1))
            else:
                t, p = np.nan, float(d.mean() >= epsilon)
            row.update(rho_f=w_f.mean(), rho_h=w_h.mean(), t=t, p_value=p)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("human")
    tested = table["p_value"].notna()
    if (~tested).any():
        warnings.warn(
            f"{int((~tested).sum())} human(s) have fewer than {min_instances} usable items and were left out: "
            f"{list(table.index[~tested][:5])}",
            stacklevel=2,
        )
    if not tested.any():
        raise ValueError(f"no human has {min_instances} items co-labeled by the judge and another human")
    table["rejected"] = False
    table.loc[tested, "rejected"] = benjamini_yekutieli(table.loc[tested, "p_value"], q)
    omega = float(table.loc[tested, "rejected"].mean())
    return AltTestResult(
        winning_rate=omega,
        passed=omega >= 0.5,
        advantage_prob=float(table.loc[tested, "rho_f"].mean()),
        per_annotator=table,
        epsilon=epsilon,
        q=q,
    )
