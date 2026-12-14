"""Aggregation accuracy on public crowdsourcing datasets that have gold labels,
compared against crowd-kit's reference implementations.

uv run --group experiments python experiments/crowd_gold.py
"""

import time

import pandas as pd
from crowdkit.aggregation import MACE, DawidSkene, MajorityVote
from crowdkit.datasets import load_dataset

import judgelab as jl

DATASETS = ["relevance-2", "relevance-5", "nist-trec-relevance"]


def accuracy(pred: pd.Series, gt: pd.Series) -> float:
    gt = gt[~gt.index.duplicated()]
    common = gt.index.intersection(pred.index)
    return float((pred.loc[common].to_numpy() == gt.loc[common].to_numpy()).mean())


def main():
    rows = []
    for name in DATASETS:
        df, gt = load_dataset(name, data_dir="data/crowdkit")
        df = df.rename(columns={"task": "item_id", "worker": "annotator"})
        # TREC has a few repeat (item, worker) labels; keep the latest, as crowd-kit effectively does.
        df = df.drop_duplicates(["item_id", "annotator"], keep="last")
        ann = jl.Annotations.from_long(df[["item_id", "annotator", "label"]])
        print(
            f"{name}: {ann.n_labels:,} labels, {ann.n_items:,} items, {ann.n_annotators:,} workers, "
            f"{ann.n_classes} classes, {len(gt):,} gold"
        )
        ck = df.rename(columns={"item_id": "task", "annotator": "worker"})[["task", "worker", "label"]]
        methods = {
            "judgelab MV": lambda: jl.majority_vote(ann).consensus,
            "judgelab DS": lambda: jl.dawid_skene(ann).consensus,
            "crowd-kit MV": lambda: MajorityVote().fit_predict(ck),
            "crowd-kit DS": lambda: DawidSkene(n_iter=100).fit_predict(ck),
        }
        if ann.n_labels < 200_000:  # MACE takes minutes on the larger sets
            methods["crowd-kit MACE"] = lambda: MACE(n_iter=100).fit_predict(ck)
        for method, fn in methods.items():
            t = time.perf_counter()
            pred = fn()
            rows.append(
                {"dataset": name, "method": method, "accuracy": accuracy(pred, gt), "seconds": time.perf_counter() - t}
            )
            print(f"  {method:15s} acc={rows[-1]['accuracy']:.4f}  ({rows[-1]['seconds']:.1f}s)")
    out = pd.DataFrame(rows)
    out.to_csv("experiments/results/crowd_gold.csv", index=False)
    print(out.pivot(index="method", columns="dataset", values="accuracy").round(4).to_string())


if __name__ == "__main__":
    main()
