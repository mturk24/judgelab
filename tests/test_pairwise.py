import pytest

import judgelab as jl
from judgelab.pairwise import pair_annotations, position_bias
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
