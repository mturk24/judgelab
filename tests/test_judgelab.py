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
        jl.dawid_skene(ann)


def test_diag_prior_and_one_coin_run(panel):
    ann, truth, _, _ = panel
    for kw in ({"diag_prior": 2.0}, {"one_coin": True}):
        assert accuracy(jl.dawid_skene(ann, **kw), truth) > 0.85
