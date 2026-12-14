import numpy as np
import pandas as pd
import pytest
from scipy import stats

import judgelab as jl
from judgelab.calibrate import benjamini_yekutieli


def test_rogan_gladen_point_estimate_and_lang_reiczigel_interval():
    rng = np.random.default_rng(0)
    judge = (rng.random(1000) < 0.62).astype(int)
    human_cal = np.r_[np.ones(60), np.zeros(40)].astype(int)
    judge_cal = np.r_[np.ones(54), np.zeros(6), np.ones(8), np.zeros(32)].astype(int)  # q1 = 0.9, q0 = 0.8
    est = jl.rogan_gladen(judge, judge_cal, human_cal)

    p, q0, q1 = judge.mean(), 0.8, 0.9
    assert est.estimate == pytest.approx((p + q0 - 1) / (q0 + q1 - 1))
    assert est.details["sensitivity"] == pytest.approx(q1) and est.details["specificity"] == pytest.approx(q0)
    assert est.naive == pytest.approx(p)

    # Lee et al. (2025) Eqs. 8-12, written out independently.
    z, n, m0, m1 = stats.norm.ppf(0.975), 1000, 40, 60
    pt = (n * p + z**2 / 2) / (n + z**2)
    q0t, q1t = (m0 * q0 + 1) / (m0 + 2), (m1 * q1 + 1) / (m1 + 2)
    tht = (pt + q0t - 1) / (q0t + q1t - 1)
    dth = 2 * z**2 * (-(1 - tht) * q0t * (1 - q0t) / (m0 + 2) + tht * q1t * (1 - q1t) / (m1 + 2))
    var = (pt * (1 - pt) / (n + z**2) + (1 - tht) ** 2 * q0t * (1 - q0t) / (m0 + 2) + tht**2 * q1t * (1 - q1t) / (m1 + 2)) / (
        q0t + q1t - 1
    ) ** 2
    assert est.ci_low == pytest.approx(tht + dth - z * np.sqrt(var))
    assert est.ci_high == pytest.approx(tht + dth + z * np.sqrt(var))


def test_rogan_gladen_corrects_lenient_judge_and_covers():
    """A lenient judge (sensitivity 0.95, specificity 0.7) inflates a 40% pass rate to ~56%."""
    rng = np.random.default_rng(1)
    theta, se, sp, hits = 0.4, 0.95, 0.7, 0
    reps = 300
    for _ in range(reps):
        truth = rng.random(2000) < theta
        verdict = np.where(truth, rng.random(2000) < se, rng.random(2000) > sp)
        cal = rng.choice(2000, 200, replace=False)
        test = np.setdiff1d(np.arange(2000), cal)
        est = jl.rogan_gladen(verdict[test], verdict[cal], truth[cal])
        hits += est.ci_low <= theta <= est.ci_high
    assert est.naive > 0.5 and abs(est.estimate - theta) < abs(est.naive - theta)
    assert hits / reps > 0.9


def test_rogan_gladen_rejects_chance_judge():
    with pytest.raises(ValueError, match="no better than chance"):
        jl.rogan_gladen([1, 0, 1], [1, 1, 0, 0], [1, 0, 1, 0])


def test_ppi_mean_closed_forms():
    rng = np.random.default_rng(2)
    y = rng.normal(size=80)
    yhat = y + rng.normal(scale=0.5, size=80)
    yu = rng.normal(size=2000) + rng.normal(scale=0.5, size=2000)
    z = stats.norm.ppf(0.975)

    classical = jl.ppi_mean(y, yhat, yu, lam=0.0)
    assert classical.estimate == pytest.approx(y.mean())
    assert classical.ci_high - classical.estimate == pytest.approx(z * y.std(ddof=1) / np.sqrt(80))

    ppi = jl.ppi_mean(y, yhat, yu, lam=1.0)
    assert ppi.estimate == pytest.approx(yu.mean() - (yhat - y).mean())
    se = np.sqrt(yu.var(ddof=1) / 2000 + (y - yhat).var(ddof=1) / 80)
    assert ppi.details["se"] == pytest.approx(se)

    tuned = jl.ppi_mean(y, yhat, yu)
    lam = np.cov(y, yhat)[0, 1] / ((1 + 80 / 2000) * np.var(np.r_[yhat, yu], ddof=1))
    assert tuned.details["lam"] == pytest.approx(lam)
    assert tuned.method == "ppi++"
    # The tuned lambda (approximately) minimizes the variance and beats human-only.
    grid = [jl.ppi_mean(y, yhat, yu, lam=g).details["se"] for g in np.linspace(0, 1.5, 151)]
    assert tuned.details["se"] <= min(grid) * 1.01
    assert tuned.details["se"] < 0.7 * classical.details["se"]


def test_ppi_mean_binary_coverage_and_useless_judge():
    rng = np.random.default_rng(3)
    hits, reps, theta = 0, 400, 0.3
    for _ in range(reps):
        y = rng.random(2100) < theta
        yhat = np.where(rng.random(2100) < 0.85, y, rng.random(2100) < 0.5)  # biased toward 0.5
        est = jl.ppi_mean(y[:100], yhat[:100], yhat[100:])
        hits += est.ci_low <= theta <= est.ci_high
    assert hits / reps > 0.92
    # A judge unrelated to the truth gets lambda ~ 0.
    y = rng.random(200) < 0.5
    est = jl.ppi_mean(y, rng.random(200) < 0.5, rng.random(5000) < 0.5)
    assert abs(est.details["lam"]) < 0.2


def test_benjamini_yekutieli_matches_scipy():
    rng = np.random.default_rng(4)
    for _ in range(50):
        p = np.r_[rng.random(8) * 0.01, rng.random(12)]
        ours = benjamini_yekutieli(p, q=0.05)
        ref = stats.false_discovery_control(p, method="by") <= 0.05
        np.testing.assert_array_equal(ours, ref)


def _alt_ann(judge_acc: float, n: int = 120, seed: int = 0, n_humans: int = 5):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 3, n)
    rows = []
    for i in range(n):
        for h in rng.choice(n_humans, 3, replace=False):
            label = truth[i] if rng.random() < 0.8 else rng.integers(0, 3)
            rows.append((i, f"h{h}", int(label)))
        rows.append((i, "judge", int(truth[i] if rng.random() < judge_acc else rng.integers(0, 3))))
    kinds = {f"h{h}": jl.HUMAN for h in range(n_humans)} | {"judge": jl.LLM}
    return jl.Annotations.from_long(pd.DataFrame(rows, columns=["item_id", "annotator", "label"]), kinds=kinds)


def test_alt_test_hand_computed():
    # 3 items, humans x, y, w all on every item; judge j.
    df = pd.DataFrame(
        [(i, a, l) for i, labels in enumerate([(0, 0, 0, 0), (1, 1, 0, 1), (0, 1, 1, 1)]) for a, l in zip("xywj", labels)],
        columns=["item_id", "annotator", "label"],
    )
    ann = jl.Annotations.from_long(df)
    res = jl.alt_test(ann, "j", humans=["x", "y", "w"], epsilon=0.2, min_instances=3)
    row = res.per_annotator.loc["x"]
    # Excluding x: item0 judge 1.0 vs x 1.0 (tie), item1 judge 0.5 vs x 0.5 (tie), item2 judge 1.0 vs x 0.0.
    assert row["rho_f"] == 1.0 and row["rho_h"] == pytest.approx(2 / 3)
    d = np.array([0, 0, -1])
    t = (d.mean() - 0.2) / (d.std(ddof=1) / np.sqrt(3))
    assert row["t"] == pytest.approx(t)
    assert row["p_value"] == pytest.approx(stats.t.cdf(t, df=2))


def test_alt_test_good_judge_passes_bad_judge_fails():
    good = jl.alt_test(_alt_ann(0.85), "judge", epsilon=0.15)
    bad = jl.alt_test(_alt_ann(0.3, seed=1), "judge", epsilon=0.15)
    assert good.passed and good.winning_rate >= 0.8
    assert not bad.passed and bad.winning_rate == 0
    assert good.advantage_prob > bad.advantage_prob
    assert set(good.per_annotator.columns) >= {"n", "rho_f", "rho_h", "t", "p_value", "rejected"}


def test_alt_test_neg_rmse_on_numeric_scores():
    ann = _alt_ann(0.85, seed=2)
    ann = jl.Annotations.from_wide(ann.to_frame() + 1, classes=[1, 2, 3], kinds=ann.kinds)
    res = jl.alt_test(ann, "judge", scoring="neg_rmse", epsilon=0.15)
    assert res.passed
