"""Dawid-Skene accuracy as a function of the diagonal prior, including the
default diag_prior="auto", on the crowdsourcing benchmarks (accuracy vs gold)
and on MT-Bench (accuracy at predicting a held-out human label, mean of 20
hold-outs as in mt_bench.py).

uv run --group experiments python experiments/diag_prior_grid.py
"""

import warnings

import numpy as np
import pandas as pd
from crowdkit.datasets import load_dataset

import judgelab as jl
from crowd_gold import DATASETS, accuracy  # sibling scripts in experiments/
from mt_bench import CLASSES, GPT4, load

warnings.filterwarnings("ignore", category=UserWarning)
GRID = [0, 1, 2, 5, 10, 20]


def evaluate(ann: jl.Annotations, score) -> dict:
    row = {f"diag={d}": score(jl.dawid_skene(ann, diag_prior=d)) for d in GRID}
    row["auto"] = score(jl.dawid_skene(ann))
    row["MV"] = score(jl.majority_vote(ann))
    n = ann.n_labels_per_item.astype(float)
    row.update(auto_value=jl.auto_diag_prior(ann), labels_per_item=n.mean(), peers_per_label=(n * (n - 1)).sum() / n.sum())
    return row


def main():
    rows = {}
    for name in DATASETS:
        df, gt = load_dataset(name, data_dir="data/crowdkit")
        df = df.rename(columns={"task": "item_id", "worker": "annotator"}).drop_duplicates(["item_id", "annotator"], keep="last")
        ann = jl.Annotations.from_long(df[["item_id", "annotator", "label"]])
        rows[name] = evaluate(ann, lambda r: accuracy(r.consensus, gt))
        print(name, {k: round(v, 4) for k, v in rows[name].items()}, flush=True)

    df = load()
    humans_per_item = df[df["annotator"] != GPT4].groupby("item_id").size()
    multi = humans_per_item[humans_per_item >= 2].index
    per_seed = {"mt-bench humans": [], "mt-bench +GPT-4": []}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        cand = df[df["item_id"].isin(multi) & (df["annotator"] != GPT4)]
        held = cand.groupby("item_id").sample(n=1, random_state=rng.integers(1 << 31))
        rest = df.drop(held.index)
        truth = held.set_index("item_id")["label"]
        score = lambda r: float((r.consensus.loc[truth.index] == truth).mean())
        per_seed["mt-bench humans"].append(evaluate(jl.Annotations.from_long(rest[rest["annotator"] != GPT4], classes=CLASSES), score))
        per_seed["mt-bench +GPT-4"].append(evaluate(jl.Annotations.from_long(rest, classes=CLASSES), score))
    for name, seeds in per_seed.items():
        rows[name] = pd.DataFrame(seeds).mean().to_dict()

    out = pd.DataFrame(rows).T
    acc_cols = [c for c in out.columns if c.startswith("diag=")]
    out["best_fixed"] = out[acc_cols].max(axis=1)
    out["auto_minus_best"] = out["auto"] - out["best_fixed"]
    out.to_csv("experiments/results/diag_prior_grid.csv")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
