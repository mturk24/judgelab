"""Human-anchored aggregation vs majority vote and Dawid-Skene on synthetic
data in the realistic regime: 5 LLM judges label every item, three of them
from one family with correlated errors (rho = 0, 0.3, 0.6); 3 humans label
~5% of items each. Reports consensus accuracy against the planted truth,
how well each method recovers each judge's true accuracy, and
dependence_check on the judge pairs. (MT-Bench numbers for
anchored_dawid_skene are in mt_bench.py.)

uv run --group experiments python experiments/anchored_sim.py
"""

import warnings

import numpy as np
import pandas as pd

import judgelab as jl
from judgelab.simulate import AnnotatorSpec, simulate

warnings.filterwarnings("ignore", category=UserWarning)


SIM_CLASSES = ["fail", "pass"]


def sim_specs():
    k = len(SIM_CLASSES)
    specs = {f"human_{i}": AnnotatorSpec.accurate(0.9, k, coverage=0.05, kind=jl.HUMAN) for i in range(3)}
    for i in range(3):
        specs[f"openai_{i}"] = AnnotatorSpec.accurate(0.75, k, group="openai")
    specs["anthropic_0"] = AnnotatorSpec.accurate(0.8, k, group="anthropic")
    specs["google_0"] = AnnotatorSpec.biased(0.85, k, toward=1, rate=0.3, group="google")
    return specs


def synthetic(n_seeds: int = 20, rhos=(0.0, 0.3, 0.6)) -> tuple[pd.DataFrame, pd.DataFrame]:
    acc_rows, judge_rows = [], []
    for rho in rhos:
        specs = sim_specs()
        families = {a: s.group for a, s in specs.items() if s.group}
        for seed in range(n_seeds):
            labels, truth, kinds = simulate(2000, SIM_CLASSES, specs, prior=[0.4, 0.6], seed=seed, group_corr={"openai": rho})
            ann = jl.Annotations.from_long(labels, classes=SIM_CLASSES, kinds=kinds)
            truth = truth.loc[ann.items]
            t = truth.map(SIM_CLASSES.index).to_numpy()
            methods = {
                "MV": lambda: jl.majority_vote(ann),
                "DS (auto)": lambda: jl.dawid_skene(ann),
                "anchored DS": lambda: jl.anchored_dawid_skene(ann),
                "anchored DS + families": lambda: jl.anchored_dawid_skene(ann, families=families),
            }
            for name, fn in methods.items():
                res = fn()
                acc_rows.append({"rho": rho, "seed": seed, "method": name, "accuracy": float((res.consensus == truth).mean())})
                if "est_accuracy" in res.annotator_stats:
                    for a, s in specs.items():
                        if s.kind == jl.LLM:
                            true_acc = float(np.mean(s.confusion[t, t]))
                            judge_rows.append({"rho": rho, "seed": seed, "method": name, "judge": a,
                                               "true_accuracy": true_acc, "est_accuracy": res.annotator_stats.loc[a, "est_accuracy"]})
            if seed == 0 and rho == max(rhos):
                for name, res in (("DS (auto)", jl.dawid_skene(ann)), ("anchored DS", jl.anchored_dawid_skene(ann))):
                    dc = jl.dependence_check(res, families=families)
                    print(f"\n   dependence_check on {name}, rho={rho}, seed 0:")
                    print(dc.drop(columns=["family_a", "family_b"]).round(3).to_string(index=False))
    return pd.DataFrame(acc_rows), pd.DataFrame(judge_rows)


def main():
    print("Synthetic: 3 correlated same-family judges + 2 independent judges + 3 humans at 5% coverage each")
    acc, judges = synthetic()
    print("\n   consensus accuracy vs planted truth (mean over 20 seeds)")
    print(acc.pivot_table(index="method", columns="rho", values="accuracy").round(4).to_string())
    judges["family"] = judges["judge"].str.split("_").str[0]
    print("\n   judge est_accuracy minus true accuracy (mean over seeds)")
    judges["error"] = judges["est_accuracy"] - judges["true_accuracy"]
    print(judges.pivot_table(index=["method", "family"], columns="rho", values="error").round(3).to_string())

    acc.to_csv("experiments/results/anchored_sim.csv", index=False)
    judges.to_csv("experiments/results/anchored_sim_judges.csv", index=False)


if __name__ == "__main__":
    main()
