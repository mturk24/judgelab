"""Synthetic check of judgelab.finetune.preference: flipped-pair detection
and position-bias detection. Run with `uv run python examples/preference_demo.py`."""

import numpy as np
from sklearn.metrics import roc_auc_score

import judgelab as jl
from judgelab.finetune import find_flipped_pairs, pair_annotations, position_bias, reward_model_probs
from judgelab.simulate import AnnotatorSpec, simulate


def flipped_pairs():
    rng = np.random.default_rng(0)
    n, dim = 1200, 32
    groups = np.repeat(np.arange(400), 3)
    w = rng.normal(size=dim)
    x1, x2 = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
    better_first = (x1 @ w > x2 @ w)[:, None]
    chosen, rejected = np.where(better_first, x1, x2), np.where(better_first, x2, x1)
    flipped = rng.random(n) < 0.10
    chosen, rejected = np.where(flipped[:, None], rejected, chosen), np.where(flipped[:, None], chosen, rejected)

    p = reward_model_probs(chosen, rejected, groups=groups)
    flagged = find_flipped_pairs(p).table["suspected_flip"].to_numpy()
    print(f"injected flips: {flipped.sum()} ({flipped.mean():.1%})   flagged: {flagged.sum()}")
    print(f"precision {flipped[flagged].mean():.2f}   recall {flagged[flipped].mean():.2f}   "
          f"AUROC of p_chosen {roc_auc_score(flipped, -p):.3f}\n")


def rater_position_bias():
    specs = {
        "human_1": AnnotatorSpec.accurate(0.85, 2, coverage=0.4, kind=jl.HUMAN),
        "human_2": AnnotatorSpec.accurate(0.85, 2, coverage=0.4, kind=jl.HUMAN),
        "judge_fair": AnnotatorSpec.accurate(0.85, 2),
        "judge_first_slot": AnnotatorSpec.biased(0.85, 2, toward=0, rate=0.5),
        "judge_ok": AnnotatorSpec.accurate(0.75, 2),
    }
    labels, truth, kinds = simulate(1500, ["a", "b"], specs, prior=[0.65, 0.35], seed=2)
    ann = pair_annotations(labels.rename(columns={"item_id": "pair_id", "annotator": "rater", "label": "choice"}), kinds=kinds)
    truth = truth.loc[ann.items]
    ds = jl.dawid_skene(ann)
    mv = jl.majority_vote(ann)
    print(f"consensus accuracy: majority vote {(mv.consensus == truth).mean():.3f}   "
          f"Dawid-Skene {(ds.consensus == truth).mean():.3f}")
    print(position_bias(ds).round(2).to_string())


if __name__ == "__main__":
    flipped_pairs()
    rater_position_bias()
