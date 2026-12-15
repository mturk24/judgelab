import krippendorff
import numpy as np
import pandas as pd
import pytest

import judgelab as jl
from judgelab.simulate import AnnotatorSpec, simulate

CLASSES = ["fail", "partial", "pass"]


@pytest.fixture(scope="module")
def panel():
    """3 sparse humans + 3 LLM judges, one of them lenient (says "pass" a lot)."""
    k = len(CLASSES)
    specs = {
        "human_a": AnnotatorSpec.accurate(0.85, k, coverage=0.3, kind=jl.HUMAN),
        "human_b": AnnotatorSpec.accurate(0.85, k, coverage=0.3, kind=jl.HUMAN),
        "human_c": AnnotatorSpec.accurate(0.80, k, coverage=0.3, kind=jl.HUMAN),
        "judge_strong": AnnotatorSpec.accurate(0.85, k),
        "judge_lenient": AnnotatorSpec.biased(0.85, k, toward=2, rate=0.6),
        "judge_weak": AnnotatorSpec.accurate(0.55, k),
    }
    labels, truth, kinds = simulate(2000, CLASSES, specs, prior=[0.3, 0.3, 0.4], seed=1)
    ann = jl.Annotations.from_long(labels, classes=CLASSES, kinds=kinds)
    true_acc = {a: float(np.mean([s.confusion[CLASSES.index(t)][CLASSES.index(t)] for t in truth])) for a, s in specs.items()}
    return ann, truth.loc[ann.items], specs, true_acc


def accuracy(result, truth):
    return float((result.consensus == truth).mean())


def test_from_long_roundtrip_and_validation():
    df = pd.DataFrame({"item_id": [1, 1, 2], "annotator": ["a", "b", "a"], "label": ["x", "y", "x"]})
    ann = jl.Annotations.from_long(df)
    assert ann.classes == ["x", "y"]
    assert pd.isna(ann.to_frame().loc[2, "b"])
    assert ann.to_frame().loc[1, "b"] == "y"
    with pytest.raises(ValueError, match="duplicate"):
        jl.Annotations.from_long(pd.concat([df, df.iloc[[0]]]))
    twice = pd.concat([df, pd.DataFrame({"item_id": [1], "annotator": ["a"], "label": ["y"]})])
    assert jl.Annotations.from_long(twice, duplicates="last").to_frame().loc[1, "a"] == "y"
    assert jl.Annotations.from_long(twice, duplicates="first").to_frame().loc[1, "a"] == "x"
    with pytest.raises(ValueError, match="not in classes"):
        jl.Annotations.from_long(df, classes=["x"])


def test_dawid_skene_beats_majority_vote_with_lenient_judge(panel):
    ann, truth, _, _ = panel
    mv, ds = jl.majority_vote(ann), jl.dawid_skene(ann)
    assert accuracy(ds, truth) > accuracy(mv, truth) + 0.02
    assert accuracy(ds, truth) > 0.85


def test_dawid_skene_recovers_annotator_accuracy_and_bias(panel):
    ann, _, specs, true_acc = panel
    ds = jl.dawid_skene(ann)
    est = ds.annotator_stats["est_accuracy"]
    for a, acc in true_acc.items():
        assert est[a] == pytest.approx(acc, abs=0.06), a
    # The lenient judge's estimated confusion should show the "pass" bias.
    conf = ds.confusion["judge_lenient"]
    assert conf.loc["fail", "pass"] == pytest.approx(specs["judge_lenient"].confusion[0, 2], abs=0.06)
    assert conf.loc["fail", "pass"] > 3 * ds.confusion["judge_strong"].loc["fail", "pass"]


def test_quality_is_calibrated_enough_to_flag_errors(panel):
    ann, truth, _, _ = panel
    ds = jl.dawid_skene(ann)
    flagged = ds.flagged(threshold=0.7)
    wrong = ds.consensus != truth
    # Flagged items should be much more error-prone than the rest.
    assert wrong.loc[flagged.index].mean() > 3 * wrong.drop(flagged.index).mean()
    assert list(flagged.columns[:2]) == ["consensus", "quality"]


def test_agreement_with_humans_exposes_weak_judge(panel):
    ann, *_ = panel
    stats = jl.majority_vote(ann).annotator_stats
    assert stats.loc["judge_weak", "agreement_with_humans"] < stats.loc["judge_strong", "agreement_with_humans"] - 0.15
    assert (stats["kind"] == jl.HUMAN).sum() == 3


def test_crowdlab_with_embedding_pred_probs(panel):
    ann, truth, _, _ = panel
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(len(CLASSES), 16))
    emb = centers[[CLASSES.index(t) for t in truth]] + rng.normal(scale=2.0, size=(ann.n_items, 16))
    pp = jl.pred_probs.from_embeddings(ann, emb)
    assert pp.shape == (ann.n_items, 3)
    np.testing.assert_allclose(pp.sum(axis=1), 1)
    cl = jl.crowdlab(ann, pp)
    assert accuracy(cl, truth) > accuracy(jl.majority_vote(ann), truth)
    assert cl.annotator_stats["crowdlab_quality"].idxmin() == "judge_weak"


def test_from_judge_logprobs_excluding_that_judge(panel):
    ann, truth, _, _ = panel
    rows = [{t: 0.0, "pass": -1.0} if t != "pass" else {"pass": 0.0} for t in truth]
    pp = jl.pred_probs.from_judge_logprobs(ann, rows)
    np.testing.assert_allclose(pp.sum(axis=1), 1)
    assert (pp.argmax(axis=1) == [CLASSES.index(t) for t in truth]).all()


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_krippendorff_matches_reference(panel, level):
    ann, *_ = panel
    ann = jl.Annotations.from_wide(ann.to_frame().replace({"fail": 1, "partial": 2, "pass": 3}), classes=[1, 2, 3])
    ours = jl.krippendorff_alpha(ann, level=level)
    ref = krippendorff.alpha(reliability_data=ann.to_frame().T.to_numpy(dtype=float), level_of_measurement=level)
    assert ours == pytest.approx(ref, abs=1e-9)


def test_pairwise_agreement(panel):
    ann, *_ = panel
    pw = jl.pairwise_agreement(ann).set_index(["annotator_a", "annotator_b"])
    assert pw.loc[("judge_strong", "judge_weak"), "n_overlap"] == ann.n_items
    assert pw["kappa"].between(-1, 1).all()


@pytest.mark.filterwarnings("ignore:only .* labels per item")
def test_dawid_skene_warns_on_collapsed_class():
    """Sparse data where one annotator says "tie" a lot but nobody corroborates."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):
        for a in rng.choice(40, size=1 + (i % 4 == 0), replace=False):
            label = "tie" if a < 10 and rng.random() < 0.7 else rng.choice(["a", "b"])
            rows.append((i, f"w{a}", label))
    ann = jl.Annotations.from_long(pd.DataFrame(rows, columns=["item_id", "annotator", "label"]))
    with pytest.warns(UserWarning, match="collapsed"):
        jl.dawid_skene(ann, diag_prior=0)


def test_diag_prior_and_one_coin_run(panel):
    ann, truth, _, _ = panel
    for kw in ({"diag_prior": 2.0}, {"one_coin": True}):
        assert accuracy(jl.dawid_skene(ann, **kw), truth) > 0.85


def test_auto_diag_prior_closed_form():
    def ann_with(labels_per_item):
        rows = [(i, f"w{a}", "x" if a % 2 else "y") for i, n in enumerate(labels_per_item) for a in range(n)]
        return jl.Annotations.from_long(pd.DataFrame(rows, columns=["item_id", "annotator", "label"]))

    assert jl.auto_diag_prior(ann_with([5] * 10)) == pytest.approx((2 / 4) ** 2)
    # 10 items with 1 label + 10 with 3: s = 10 * 3 * 2 / 40 = 1.5
    assert jl.auto_diag_prior(ann_with([1] * 10 + [3] * 10)) == pytest.approx((2 / 1.5) ** 2)
    assert jl.auto_diag_prior(ann_with([1] * 10)) == 20.0
    assert jl.auto_diag_prior(ann_with([1] * 99 + [2])) == 20.0  # capped


def test_dawid_skene_auto_matches_explicit_value(panel):
    ann, *_ = panel
    auto, explicit = jl.dawid_skene(ann), jl.dawid_skene(ann, diag_prior=jl.auto_diag_prior(ann))
    pd.testing.assert_frame_equal(auto.posterior, explicit.posterior)
    assert jl.auto_diag_prior(ann) < 1  # redundant panel: auto stays close to classic DS
    with pytest.raises(ValueError, match="auto"):
        jl.dawid_skene(ann, diag_prior="big")


def test_auto_diag_prior_fixes_sparse_collapse():
    """Mostly one label per item from many sparse annotators: classic DS
    collapses, "auto" stays close to majority vote, and both warn."""
    specs = {f"w{a}": AnnotatorSpec.accurate(0.7, 3, coverage=0.04) for a in range(30)}
    labels, truth, _ = simulate(1500, CLASSES, specs, prior=[0.5, 0.3, 0.2], seed=3)
    ann = jl.Annotations.from_long(labels, classes=CLASSES)
    truth = truth.loc[ann.items]
    with pytest.warns(UserWarning, match="majority_vote"):
        auto = jl.dawid_skene(ann)
    with pytest.warns(UserWarning):
        classic = jl.dawid_skene(ann, diag_prior=0)
    assert accuracy(auto, truth) > accuracy(classic, truth) + 0.02
    assert accuracy(auto, truth) >= accuracy(jl.majority_vote(ann), truth) - 0.02


def test_simulate_group_corr_preserves_marginals_and_correlates_errors():
    k, acc, rho = 2, 0.75, 0.5
    specs = {f"j{i}": AnnotatorSpec.accurate(acc, k, group="fam") for i in range(2)}
    specs["solo"] = AnnotatorSpec.accurate(acc, k)
    labels, truth, _ = simulate(20000, ["n", "y"], specs, seed=0, group_corr={"fam": rho})
    wide = labels.pivot(index="item_id", columns="annotator", values="label").loc[truth.index]
    wrong = wide.ne(truth, axis=0)
    assert wrong.mean().to_numpy() == pytest.approx([1 - acc] * 3, abs=0.015)
    # Both wrong: rho * (1 - acc) + (1 - rho) * (1 - acc)^2 within the family, (1 - acc)^2 otherwise.
    assert (wrong["j0"] & wrong["j1"]).mean() == pytest.approx(rho * 0.25 + (1 - rho) * 0.0625, abs=0.01)
    assert (wrong["j0"] & wrong["solo"]).mean() == pytest.approx(0.0625, abs=0.01)


@pytest.fixture(scope="module")
def correlated_panel():
    """Realistic regime: 4 LLM judges on every item (3 from one family with
    correlated errors), 3 humans at 5% coverage each."""
    k = 2
    specs = {f"human_{i}": AnnotatorSpec.accurate(0.9, k, coverage=0.05, kind=jl.HUMAN) for i in range(3)}
    specs |= {f"openai_{i}": AnnotatorSpec.accurate(0.75, k, group="openai") for i in range(3)}
    specs["anthropic"] = AnnotatorSpec.accurate(0.8, k, group="anthropic")
    specs["google"] = AnnotatorSpec.biased(0.85, k, toward=1, rate=0.3, group="google")
    labels, truth, kinds = simulate(2000, ["fail", "pass"], specs, prior=[0.4, 0.6], seed=0, group_corr={"openai": 0.6})
    ann = jl.Annotations.from_long(labels, classes=["fail", "pass"], kinds=kinds)
    families = {a: s.group for a, s in specs.items() if s.group}
    return ann, truth.loc[ann.items], specs, families


def test_anchored_dawid_skene_resists_correlated_judges(correlated_panel):
    ann, truth, specs, families = correlated_panel
    ds, mv = jl.dawid_skene(ann), jl.majority_vote(ann)
    anchored = jl.anchored_dawid_skene(ann, families=families)
    assert accuracy(anchored, truth) > accuracy(mv, truth) + 0.03
    assert accuracy(anchored, truth) > accuracy(ds, truth) + 0.05
    # DS over-trusts the correlated family; anchoring estimates it against humans.
    t = truth.map(["fail", "pass"].index).to_numpy()
    true_acc = {a: float(np.mean(s.confusion[t, t])) for a, s in specs.items()}
    assert ds.annotator_stats.loc["openai_0", "est_accuracy"] > true_acc["openai_0"] + 0.1
    est = anchored.annotator_stats["est_accuracy"]
    for judge in ("openai_0", "openai_1", "openai_2", "anthropic", "google"):
        assert est[judge] == pytest.approx(true_acc[judge], abs=0.07), judge
    assert anchored.annotator_stats.loc["openai_0", "n_anchor_labels"] < 400


def test_anchored_dawid_skene_gold_only_closed_form():
    """With only gold items as anchors, a judge's confusion is its smoothed
    empirical confusion against gold, and gold items keep their label."""
    labels, truth, _ = simulate(300, CLASSES, {"j1": AnnotatorSpec.accurate(0.7, 3), "j2": AnnotatorSpec.accurate(0.8, 3)}, seed=5)
    ann = jl.Annotations.from_long(labels, classes=CLASSES)
    truth = truth.loc[ann.items]
    gold = truth.iloc[:60]
    res = jl.anchored_dawid_skene(ann, gold=gold, smoothing=0.5)
    j1 = ann.to_frame().loc[gold.index, "j1"]
    counts = pd.crosstab(gold, j1).reindex(index=CLASSES, columns=CLASSES, fill_value=0) + 0.5
    expected = counts.div(counts.sum(axis=1), axis=0).to_numpy()
    np.testing.assert_allclose(res.confusion["j1"].to_numpy(), expected)
    assert (res.consensus.loc[gold.index] == gold).all()
    assert (res.quality.loc[gold.index] == 1).all()
    with pytest.raises(ValueError, match="anchor"):
        jl.anchored_dawid_skene(ann)


def test_anchored_dawid_skene_clamps_gold_among_humans(panel):
    ann, truth, _, _ = panel
    gold = truth.iloc[:100]
    res = jl.anchored_dawid_skene(ann, gold=gold)
    assert (res.consensus.loc[gold.index] == gold).all()
    assert accuracy(res, truth) > 0.85


def _expected_agreement_reference(result, a, b):
    """Loop-based reference for dependence_check's expected agreement."""
    ann, prior = result.annotations, result.prior.to_numpy()
    codes, conf = ann.codes, result.confusion.array
    ia, ib = ann.annotators.get_loc(a), ann.annotators.get_loc(b)
    e = []
    for i in range(ann.n_items):
        if np.isnan(codes[i, ia]) or np.isnan(codes[i, ib]):
            continue
        q = prior.copy()
        for m in range(ann.n_annotators):
            if m not in (ia, ib) and not np.isnan(codes[i, m]):
                q = q * conf[m, :, int(codes[i, m])]
        q /= q.sum()
        e.append(sum(q[k] * sum(conf[ia, k, j] * conf[ib, k, j] for j in range(ann.n_classes)) for k in range(ann.n_classes)))
    return float(np.mean(e))


def test_dependence_check_matches_reference_and_flags_correlated_pair():
    k = 2
    specs = {f"ind_{i}": AnnotatorSpec.accurate(0.75, k) for i in range(5)}
    specs |= {f"fam_{i}": AnnotatorSpec.accurate(0.75, k, group="fam") for i in range(2)}
    labels, _, _ = simulate(1500, ["n", "y"], specs, seed=1, group_corr={"fam": 0.5})
    ann = jl.Annotations.from_long(labels)
    ds = jl.dawid_skene(ann)
    families = {a: a.split("_")[0] for a in specs}
    dc = jl.dependence_check(ds, families=families, n_boot=500)
    assert len(dc) == 21
    top = dc.iloc[0]
    assert {top["annotator_a"], top["annotator_b"]} == {"fam_0", "fam_1"} and top["same_family"]
    assert top["p_value"] < 0.01 and top["excess"] > 3 * dc.iloc[1:]["excess"].max()
    assert top["expected"] == pytest.approx(_expected_agreement_reference(ds, "fam_0", "fam_1"))
    with pytest.raises(ValueError, match="dawid_skene"):
        jl.dependence_check(jl.majority_vote(ann))


def test_dependence_check_is_conservative_under_independence():
    p = []
    for seed in range(5):
        labels, _, _ = simulate(1500, ["n", "y"], {f"j{i}": AnnotatorSpec.accurate(0.75, 2) for i in range(6)}, seed=seed)
        p += list(jl.dependence_check(jl.dawid_skene(jl.Annotations.from_long(labels)), n_boot=500)["p_value"])
    assert np.mean(np.array(p) < 0.05) <= 0.05


def test_dependence_check_on_anchored_result_separates_family(correlated_panel):
    ann, _, _, families = correlated_panel
    dc = jl.dependence_check(jl.anchored_dawid_skene(ann), families=families, n_boot=500)
    assert set(dc["annotator_a"]) | set(dc["annotator_b"]) == set(ann.of_kind(jl.LLM))
    within = dc[dc["same_family"]]
    assert len(within) == 3 and dc.head(3)["same_family"].all()
    assert within["excess"].min() > 3 * dc[~dc["same_family"]]["excess"].max()


def test_effective_judges_independent_vs_correlated():
    k = 2
    specs = {f"j{i}": AnnotatorSpec.accurate(0.75, k) for i in range(6)}
    labels, truth, kinds = simulate(5000, ["n", "y"], specs, seed=3)
    ann = jl.Annotations.from_long(labels, classes=["n", "y"], kinds=kinds)
    eff = jl.effective_judges(ann, reference=truth, n_boot=100)
    assert eff.n_judges == 6 and eff.n_items == 5000
    assert abs(eff.mean_error_corr) < 0.02 and eff.n_eff_kish > 5.5 and eff.n_eff_eigen > 5.5

    # 4 judges in one family share errors with rho = 0.6 (error correlation 0.6
    # within the family, 0 elsewhere): mean rho = 6 * 0.6 / 15 = 0.24, so
    # n_eff = 6 / (1 + 5 * 0.24) = 2.73.
    specs = {f"fam{i}": AnnotatorSpec.accurate(0.75, k, group="fam") for i in range(4)}
    specs |= {f"solo{i}": AnnotatorSpec.accurate(0.75, k) for i in range(2)}
    labels, truth, kinds = simulate(20000, ["n", "y"], specs, seed=4, group_corr={"fam": 0.6})
    ann = jl.Annotations.from_long(labels, classes=["n", "y"], kinds=kinds)
    eff = jl.effective_judges(ann, reference=truth, n_boot=100)
    assert eff.mean_error_corr == pytest.approx(0.24, abs=0.02)
    assert eff.n_eff_kish == pytest.approx(6 / 2.2, abs=0.15)
    assert eff.ci[0] < eff.n_eff_kish < eff.ci[1]
    assert eff.error_corr.loc["fam0", "fam1"] == pytest.approx(0.6, abs=0.03)
    assert abs(eff.error_corr.loc["fam0", "solo0"]) < 0.03


def test_human_reference_requires_unanimous_humans():
    df = pd.DataFrame(
        {
            "item_id": [1, 1, 2, 2, 3, 4, 4, 1, 2, 3, 4],
            "annotator": ["h1", "h2", "h1", "h2", "h1", "h1", "h2", "llm", "llm", "llm", "llm"],
            "label": ["a", "a", "a", "b", "a", "b", "b", "a", "a", "b", "a"],
        }
    )
    kinds = {"h1": jl.HUMAN, "h2": jl.HUMAN, "llm": jl.LLM}
    ann = jl.Annotations.from_long(df, classes=["a", "b"], kinds=kinds)
    ref = jl.human_reference(ann)
    assert ref.to_dict() == {1: "a", 4: "b"}  # item 2 split, item 3 has one human
    assert jl.human_reference(ann, min_humans=1).to_dict() == {1: "a", 3: "a", 4: "b"}
