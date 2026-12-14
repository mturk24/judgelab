"""Synthetic check of judgelab.pairwise: a judge that favours the first slot.
Run with `uv run python examples/position_bias_demo.py`."""

import judgelab as jl
from judgelab.pairwise import pair_annotations, position_bias
from judgelab.simulate import AnnotatorSpec, simulate


def main():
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
    mv = jl.majority_vote(ann)
    print(
        f"consensus accuracy: majority vote {(mv.consensus == truth).mean():.3f}   "
        f"Dawid-Skene {(ds.consensus == truth).mean():.3f}"
    )
    print(position_bias(ds).round(2).to_string())


if __name__ == "__main__":
    main()
