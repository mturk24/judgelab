"""LLM judge vs human experts on MT-Bench pairwise judgments
(lmsys/mt_bench_human_judgments; Zheng et al. 2023, "Judging LLM-as-a-Judge").

1. Reproduce the paper's agreement numbers (GPT-4 vs human, human vs human).
2. Held-out human prediction: hide one human label per multi-labeled item and
   predict it from the remaining labels with each aggregation method.
3. Per-annotator reliability from Dawid-Skene.

uv run --group experiments python experiments/mt_bench.py
"""

import glob
from itertools import combinations

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

import judgelab as jl

KEY = ["question_id", "model_a", "model_b", "turn"]
CLASSES = ["model_a", "model_b", "tie"]
GPT4 = "gpt4_pair"


def load() -> pd.DataFrame:
    path = snapshot_download("lmsys/mt_bench_human_judgments", repo_type="dataset", local_dir="data/mt_bench")
    frames = [pd.read_parquet(f) for f in sorted(glob.glob(f"{path}/data/*.parquet"))]
    df = pd.concat(frames, ignore_index=True)
    # GPT-4 is run in both orders; disagreement between orders is reported as a tie.
    df["label"] = df["winner"].replace({"tie (inconsistent)": "tie", "tie (bothbad)": "tie"})
    df["item_id"] = df[KEY].astype(str).agg("|".join, axis=1)
    return df.rename(columns={"judge": "annotator"})[["item_id", "annotator", "label"]]


def random_pair_agreement(df: pd.DataFrame, a_filter, b_filter, drop_ties: bool) -> tuple[float, int]:
    """Paper's metric: agreement over all (judge a, judge b) label pairs on the
    same item, a != b. With drop_ties, pairs where either says tie are excluded."""
    hits, n = 0, 0
    for _, g in df.groupby("item_id"):
        labels = list(zip(g["annotator"], g["label"]))
        for (a, la), (b, lb) in combinations(labels, 2):
            for (x, lx), (y, ly) in (((a, la), (b, lb)), ((b, lb), (a, la))):
                if not (a_filter(x) and b_filter(y)):
                    continue
                if drop_ties and "tie" in (lx, ly):
                    continue
                hits += lx == ly
                n += 1
    return hits / n, n


def heldout_prediction(df: pd.DataFrame, kinds: dict, n_seeds: int = 20) -> pd.DataFrame:
    """For each item with >=2 human labels, hold out one human label (chosen
    at random) and predict it from everything else."""
    humans_per_item = df[df["annotator"] != GPT4].groupby("item_id").size()
    multi = humans_per_item[humans_per_item >= 2].index
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        cand = df[df["item_id"].isin(multi) & (df["annotator"] != GPT4)]
        held = cand.groupby("item_id").sample(n=1, random_state=rng.integers(1 << 31))
        rest = df.drop(held.index)
        truth = held.set_index("item_id")["label"]

        def acc(result_or_series, name):
            pred = getattr(result_or_series, "consensus", result_or_series)
            common = truth.index.intersection(pred.index)
            rows.append({"seed": seed, "method": name, "accuracy": float((pred.loc[common] == truth.loc[common]).mean()), "n": len(common)})

        humans_only = rest[rest["annotator"] != GPT4]
        ann_h = jl.Annotations.from_long(humans_only, classes=CLASSES)
        ann_all = jl.Annotations.from_long(rest, classes=CLASSES, kinds=kinds)
        acc(jl.majority_vote(ann_h), "MV humans")
        acc(jl.dawid_skene(ann_h), "DS humans")
        acc(jl.majority_vote(ann_all), "MV humans + GPT-4")
        acc(jl.dawid_skene(ann_all), "DS humans + GPT-4")
        acc(rest[rest["annotator"] == GPT4].set_index("item_id")["label"], "GPT-4 alone")
    return pd.DataFrame(rows)


def main():
    df = load()
    kinds = {a: (jl.LLM if a == GPT4 else jl.HUMAN) for a in df["annotator"].unique()}
    ann = jl.Annotations.from_long(df, classes=CLASSES, kinds=kinds)
    print(f"{ann.n_labels:,} labels, {ann.n_items:,} items, {ann.n_annotators} annotators "
          f"({len(ann.of_kind(jl.HUMAN))} humans + GPT-4)\n")

    is_h, is_g = (lambda a: a != GPT4), (lambda a: a == GPT4)
    print("1. Agreement on random judge pairs (paper Table 2, setup S2: GPT-4 66% / 85%, human 63% / 81%)")
    for drop_ties in (False, True):
        g_h, n1 = random_pair_agreement(df, is_g, is_h, drop_ties)
        h_h, n2 = random_pair_agreement(df, is_h, is_h, drop_ties)
        tag = "w/o ties" if drop_ties else "with ties"
        print(f"   {tag:9s}  GPT-4 vs human {g_h:.1%} (n={n1:,})   human vs human {h_h:.1%} (n={n2:,})")

    humans = ann.select(ann.of_kind(jl.HUMAN))
    print(f"\n   Krippendorff alpha (humans, nominal): {jl.krippendorff_alpha(humans):.3f}")

    print("\n2. Predicting a held-out human judgment (20 random hold-outs)")
    ho = heldout_prediction(df, kinds)
    summary = ho.groupby("method")["accuracy"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    print(f"   items per hold-out: {int(ho['n'].median())}")
    print(summary.round(4).to_string())

    print("\n3. Dawid-Skene annotator reliability (annotators with >= 30 labels)")
    ds = jl.dawid_skene(ann)
    stats = ds.annotator_stats[ds.annotator_stats["n_labels"] >= 30].sort_values("est_accuracy")
    print(stats.round(3).to_string())
    print("\n   GPT-4 confusion, P(GPT-4 says | consensus):")
    print(ds.confusion[GPT4].round(2).to_string())

    ho.to_csv("experiments/results/mt_bench_heldout.csv", index=False)
    stats.to_csv("experiments/results/mt_bench_annotators.csv")


if __name__ == "__main__":
    main()
