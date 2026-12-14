from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import judgelab as jl
from judgelab.pairwise import order_consistency, pair_annotations, position_bias, swapped_annotations, upset_agreement
from judgelab.simulate import AnnotatorSpec, simulate


def test_position_bias_identifies_biased_judge():
    """"a" really is better 65% of the time, so a raw rate_a is misleading;
    only the confusion-based bias should single out the biased judge."""
    specs = {
        "human_1": AnnotatorSpec.accurate(0.85, 2, coverage=0.4, kind=jl.HUMAN),
        "human_2": AnnotatorSpec.accurate(0.85, 2, coverage=0.4, kind=jl.HUMAN),
        "judge_fair": AnnotatorSpec.accurate(0.85, 2),
        "judge_first_slot": AnnotatorSpec.biased(0.85, 2, toward=0, rate=0.5),
        "judge_ok": AnnotatorSpec.accurate(0.75, 2),
    }
    labels, truth, kinds = simulate(1500, ["a", "b"], specs, prior=[0.65, 0.35], seed=2)
    labels = labels.rename(columns={"item_id": "pair_id", "annotator": "rater", "label": "choice"})
    ann = pair_annotations(labels, kinds=kinds)
    truth = truth.loc[ann.items]

    ds = jl.dawid_skene(ann)
    assert (ds.consensus == truth).mean() > (jl.majority_vote(ann).consensus == truth).mean()

    pb = position_bias(ds)
    assert pb.index[0] == "judge_first_slot"
    assert pb.loc["judge_first_slot", "bias"] > 0.35
    assert pb.drop("judge_first_slot")["bias"].abs().max() < 0.1
    # Fair judges also pick "a" ~65% of the time; rate_a alone can't separate them.
    assert pb.loc["judge_fair", "rate_a"] > 0.55


def test_position_bias_requires_dawid_skene():
    labels, _, _ = simulate(50, ["a", "b"], {"r1": AnnotatorSpec.accurate(0.8, 2), "r2": AnnotatorSpec.accurate(0.8, 2)})
    ann = pair_annotations(labels.rename(columns={"item_id": "pair_id", "annotator": "rater", "label": "choice"}))
    with pytest.raises(ValueError, match="dawid_skene"):
        position_bias(jl.majority_vote(ann))


def _swapped_rows():
    # (item, rater, order, choice as shown)
    return pd.DataFrame(
        [
            # fair: consistent on p1 (a), p2 (b), tie on p3 both ways
            ("p1", "fair", "ab", "a"), ("p1", "fair", "ba", "b"),
            ("p2", "fair", "ab", "b"), ("p2", "fair", "ba", "a"),
            ("p3", "fair", "ab", "tie"), ("p3", "fair", "ba", "tie"),
            # first: always picks the first slot
            ("p1", "first", "ab", "a"), ("p1", "first", "ba", "a"),
            ("p2", "first", "ab", "a"), ("p2", "first", "ba", "a"),
            ("p3", "first", "ab", "a"), ("p3", "first", "ba", "tie"),
            # once: only judged p1 in one order
            ("p1", "once", "ba", "a"),
        ],
        columns=["item_id", "rater", "order", "choice"],
    )


def test_order_consistency_counts():
    oc = order_consistency(_swapped_rows())
    assert oc.loc["fair", "consistency"] == 1.0
    assert oc.loc["fair", "primacy_rate"] == 0.5
    assert oc.loc["fair", "position_bias"] == 0.0
    assert oc.loc["fair", "tie_rate"] == pytest.approx(2 / 6)
    assert oc.loc["first", "consistency"] == 0.0
    assert oc.loc["first", "primacy_rate"] == 1.0
    assert oc.loc["first", "position_bias"] == pytest.approx(2 / 3)  # p1, p2 first-both; p3 not
    assert oc.loc["once", "n_pairs"] == 0 and np.isnan(oc.loc["once", "consistency"])


def test_swapped_annotations_canonical_labels():
    ann = swapped_annotations(_swapped_rows(), kinds={"fair": jl.HUMAN, "first": jl.LLM, "once": jl.HUMAN})
    wide = ann.to_frame()
    assert list(wide.loc[["p1", "p2", "p3"], "fair"]) == ["a", "b", "tie"]
    assert list(wide.loc[["p1", "p2", "p3"], "first"]) == ["tie", "tie", "tie"]  # MT-Bench convention
    assert wide.loc["p1", "once"] == "b"  # shown b-first, picked the first slot
    dropped = swapped_annotations(_swapped_rows(), inconsistent="drop").to_frame()
    assert "first" not in dropped.columns


def test_order_consistency_on_simulated_primacy_judge():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        better = rng.choice(["a", "b"])
        for order in ("ab", "ba"):
            first_is = "a" if order == "ab" else "b"
            for rater, p_first in (("fair", 0.0), ("biased", 0.4)):
                pick = first_is if rng.random() < p_first else (better if rng.random() < 0.85 else {"a": "b", "b": "a"}[better])
                rows.append((i, rater, order, "a" if pick == first_is else "b"))
    oc = order_consistency(pd.DataFrame(rows, columns=["item_id", "rater", "order", "choice"]))
    assert abs(oc.loc["fair", "position_bias"]) < 0.05 and abs(oc.loc["fair", "primacy_rate"] - 0.5) < 0.05
    assert oc.loc["biased", "position_bias"] > 0.3 and oc.loc["biased", "primacy_rate"] > 0.65
    assert oc.loc["biased", "consistency"] < oc.loc["fair", "consistency"] - 0.2


def test_upset_agreement_hand_example():
    # Strength: weak < strong. Item 1: h1 and h2 pick the underdog, h3 picks strong, judge ties.
    # Item 2: h1 picks the underdog, h2 ties, judge picks the underdog. Item 3: no upsets.
    df = pd.DataFrame(
        [
            (1, "h1", "weak", "strong", "a"), (1, "h2", "weak", "strong", "a"), (1, "h3", "weak", "strong", "b"),
            (1, "judge", "weak", "strong", "tie"),
            (2, "h1", "strong", "weak", "b"), (2, "h2", "strong", "weak", "tie"), (2, "judge", "strong", "weak", "b"),
            (3, "h1", "weak", "strong", "b"), (3, "judge", "weak", "strong", "a"),
        ],
        columns=["item_id", "rater", "model_a", "model_b", "choice"],
    )
    out = upset_agreement(df, "judge", strength=["weak", "strong"]).set_index(["comparator", "comparator_ties"])
    # Human pairs: item1 (h1->h2 yes, h1->h3 no, h2->h1 yes, h2->h3 no), item2 (h1->h2 tie).
    assert out.loc[("human", "included"), "agreement"] == pytest.approx(2 / 5)
    assert out.loc[("human", "included"), "n"] == 5
    assert out.loc[("human", "excluded"), "agreement"] == pytest.approx(2 / 4)
    # Judge: item1 tie (x2 upsets), item2 agree.
    assert out.loc[("judge", "included"), "agreement"] == pytest.approx(1 / 3)
    assert out.loc[("judge", "excluded"), "n"] == 1
    # A minimum gap larger than the strength difference leaves nothing.
    assert (upset_agreement(df, "judge", strength={"weak": 0, "strong": 1}, min_gap=2)["n"] == 0).all()

    # Item 4: a lone human picks the underdog and the judge agrees. No second human saw it,
    # so by default it is left out for the judge too; matched=False counts it.
    df4 = pd.concat([df, pd.DataFrame([(4, "h1", "weak", "strong", "a"), (4, "judge", "weak", "strong", "a")], columns=df.columns)])
    m = upset_agreement(df4, "judge", strength=["weak", "strong"]).set_index(["comparator", "comparator_ties"])
    assert m.loc[("judge", "included"), "n"] == 3
    u = upset_agreement(df4, "judge", strength=["weak", "strong"], matched=False).set_index(["comparator", "comparator_ties"])
    assert u.loc[("judge", "included"), "n"] == 4
    assert u.loc[("judge", "included"), "agreement"] == pytest.approx(2 / 4)


MT_BENCH = Path(__file__).parents[1] / "data" / "mt_bench" / "data"


@pytest.mark.skipif(not MT_BENCH.exists(), reason="MT-Bench data not downloaded (run experiments/mt_bench.py)")
def test_upset_agreement_reproduces_mt_bench_numbers():
    df = pd.concat([pd.read_parquet(f, columns=["question_id", "model_a", "model_b", "winner", "judge", "turn"]) for f in sorted(MT_BENCH.glob("*.parquet"))])
    df["item_id"] = df[["question_id", "model_a", "model_b", "turn"]].astype(str).agg("|".join, axis=1)
    order = ["llama-13b", "alpaca-13b", "vicuna-13b-v1.2", "claude-v1", "gpt-3.5-turbo", "gpt-4"]
    out = upset_agreement(df, "gpt4_pair", strength=order, rater_col="judge", choice_col="winner", a="model_a", b="model_b")
    out = out.set_index(["comparator", "comparator_ties"])
    assert out.loc[("human", "included"), "agreement"] == pytest.approx(0.372, abs=5e-4)
    assert out.loc[("human", "included"), "n"] == 360
    # Matched (default): GPT-4 scored only on upsets a second human also labeled.
    assert out.loc[("gpt4_pair", "included"), "agreement"] == pytest.approx(0.333, abs=5e-4)
    assert out.loc[("gpt4_pair", "included"), "n"] == 147
    assert out.loc[("human", "excluded"), "agreement"] == pytest.approx(0.493, abs=5e-4)
    assert out.loc[("human", "excluded"), "n"] == 272
    assert out.loc[("gpt4_pair", "excluded"), "agreement"] == pytest.approx(0.458, abs=5e-4)
    assert out.loc[("gpt4_pair", "excluded"), "n"] == 107
    # Unmatched: GPT-4 on every upset label (different item set from the human baseline).
    um = upset_agreement(df, "gpt4_pair", strength=order, rater_col="judge", choice_col="winner",
                         a="model_a", b="model_b", matched=False).set_index(["comparator", "comparator_ties"])
    assert um.loc[("gpt4_pair", "included"), "agreement"] == pytest.approx(0.295, abs=5e-4)
    assert um.loc[("gpt4_pair", "included"), "n"] == 275
    # The default strength (human win rate, ties = half) gives the same ordering.
    default = upset_agreement(df, "gpt4_pair", rater_col="judge", choice_col="winner", a="model_a", b="model_b")
    pd.testing.assert_frame_equal(default.set_index(["comparator", "comparator_ties"]), out)
