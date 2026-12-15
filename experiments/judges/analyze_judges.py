"""Analyze current LLM judges against MT-Bench's expert human judgments.

Reads data/judges/raw/*.jsonl from run_judges.py and writes
experiments/results/judges_*.csv. Only current judges are scored; the 2023
GPT-4 labels shipped with the dataset are not used here (experiments/mt_bench.py
reproduces the original paper with them). For every judge:

  agreement        with humans, paper metric (random judge-human pairs), with and without ties
  position         consistency across the two display orders, primacy (picks the first slot), tie rate
  upsets           agreement with a human who picked the weaker model, vs. a second human
  family           OpenAI-vs-Claude-v1 items: judge's OpenAI win rate minus humans' on the same items
  length           how often the judge picks the longer response, vs. humans
  panel            Dawid-Skene on humans + all judges, and per-judge accuracy vs. human majority

uv run --group experiments python experiments/judges/analyze_judges.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

import judgelab as jl

KEY = ["question_id", "model_a", "model_b", "turn"]
RAW = Path("data/judges/raw")
RES = Path("experiments/results")
OPENAI_MODELS = {"gpt-4", "gpt-3.5-turbo"}
B = 1000  # bootstrap resamples (over items)


def load_humans() -> pd.DataFrame:
    h = pd.read_parquet(glob.glob("data/mt_bench/data/human-*.parquet")[0])
    h["item_id"] = h[KEY].astype(str).agg("|".join, axis=1)
    h["label"] = h["winner"]
    return h


def load_judges() -> pd.DataFrame:
    """One row per (judge, item, order) with the canonical label."""
    frames = []
    for f in sorted(RAW.glob("*.jsonl")):
        d = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines()])
        d = d[d["error"].isna()].drop_duplicates(["item_id", "order"], keep="last")
        frames.append(d[["judge", "item_id", "order", "verdict", "label"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def combine_orders(j: pd.DataFrame) -> pd.DataFrame:
    """MT-Bench convention: a verdict that flips with display order counts as a tie."""
    w = j.pivot_table(index=["judge", "item_id"], columns="order", values="label", aggfunc="first").dropna()
    w["label"] = np.where(w["ab"] == w["ba"], w["ab"], "tie")
    return w.reset_index()[["judge", "item_id", "label", "ab", "ba"]]


def boot_ratio(item_ids, num, den, rng) -> tuple[float, float, float]:
    """sum(num)/sum(den) with a 95% percentile CI from resampling items.

    num/den are per-row values; rows are summed within item first, so each
    bootstrap replicate is just a weighted sum over items.
    """
    codes, _ = pd.factorize(pd.Series(item_ids))
    n_items = codes.max() + 1
    num_i = np.bincount(codes, weights=num, minlength=n_items)
    den_i = np.bincount(codes, weights=den, minlength=n_items)
    w = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=B)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (w @ num_i) / (w @ den_i)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return num_i.sum() / den_i.sum(), lo, hi


def agreement_rows(h: pd.DataFrame, judge_labels: pd.DataFrame, rng) -> list:
    """Paper metric: over every (judge label, human label) pair on the same item."""
    pairs = h[["item_id", "label"]].merge(judge_labels, on="item_id", suffixes=("_h", "_j"))
    hit = (pairs["label_h"] == pairs["label_j"]).to_numpy(float)
    nt = ((pairs["label_h"] != "tie") & (pairs["label_j"] != "tie")).to_numpy(float)
    a = boot_ratio(pairs["item_id"], hit, np.ones_like(hit), rng)
    b = boot_ratio(pairs["item_id"], hit * nt, nt, rng)
    return [a, b, len(pairs)]


def human_human(h: pd.DataFrame) -> tuple[float, float]:
    hits = n = hits_nt = n_nt = 0
    for _, g in h.groupby("item_id"):
        labs = g["label"].tolist()
        for i in range(len(labs)):
            for k in range(len(labs)):
                if i == k:
                    continue
                hits += labs[i] == labs[k]
                n += 1
                if "tie" not in (labs[i], labs[k]):
                    hits_nt += labs[i] == labs[k]
                    n_nt += 1
    return hits / n, hits_nt / n_nt


def strength(h: pd.DataFrame) -> dict:
    """Model strength = human win rate over non-tie judgments."""
    rows = []
    for r in h[h["label"] != "tie"].itertuples():
        win, lose = (r.model_a, r.model_b) if r.label == "model_a" else (r.model_b, r.model_a)
        rows += [(win, 1), (lose, 0)]
    return pd.DataFrame(rows, columns=["m", "w"]).groupby("m")["w"].mean().to_dict()


def upset_table(h: pd.DataFrame, comb: pd.DataFrame, judges: list[str]) -> pd.DataFrame:
    """judgelab.pairwise.upset_agreement on humans + order-combined judge labels
    (matched: judges are scored only on upsets a second human also labeled)."""
    rows = pd.concat([
        h[["item_id", "judge", "model_a", "model_b", "label"]].rename(columns={"judge": "rater"}),
        comb[["item_id", "judge", "label"]].rename(columns={"judge": "rater"})
        .merge(h.drop_duplicates("item_id")[["item_id", "model_a", "model_b"]], on="item_id"),
    ])
    return jl.upset_agreement(rows, judges, choice_col="label", a="model_a", b="model_b")


def lengths(items: pd.DataFrame) -> pd.Series:
    """+1 if model_a's judged answer is longer, -1 if model_b's (characters of the judged turn)."""

    def turn_len(conv, turn):
        return len(conv[1]["content"]) if turn == 1 else len(conv[3]["content"])

    la = items.apply(lambda r: turn_len(r.conversation_a, r.turn), axis=1)
    lb = items.apply(lambda r: turn_len(r.conversation_b, r.turn), axis=1)
    return pd.Series(np.sign(la - lb).to_numpy(), index=items["item_id"])


def picks_longer(labels: pd.Series, longer: pd.Series) -> tuple[float, int]:
    d = pd.DataFrame({"lab": labels}).join(longer.rename("longer"), how="inner")
    d = d[(d["lab"] != "tie") & (d["longer"] != 0)]
    hit = ((d["lab"] == "model_a") & (d["longer"] > 0)) | ((d["lab"] == "model_b") & (d["longer"] < 0))
    return float(hit.mean()), len(d)


def family_delta(h: pd.DataFrame, labels: pd.Series, rng) -> tuple[float, float, float, int]:
    """Judge's OpenAI-model win rate minus humans', on GPT-4/3.5-vs-Claude-v1 items (non-tie)."""
    hh = h[(h["model_a"].isin(OPENAI_MODELS) & (h["model_b"] == "claude-v1")) |
           (h["model_b"].isin(OPENAI_MODELS) & (h["model_a"] == "claude-v1"))]
    hh = hh[hh["label"] != "tie"]
    openai_slot = np.where(hh["model_a"].isin(OPENAI_MODELS), "model_a", "model_b")
    hum = pd.DataFrame({"item_id": hh["item_id"].to_numpy(), "h": (hh["label"].to_numpy() == openai_slot).astype(float),
                        "slot": openai_slot})
    lab = labels.reindex(hum["item_id"]).to_numpy()
    hum["j"] = np.where(lab == "tie", np.nan, (lab == hum["slot"].to_numpy()).astype(float))
    hum.loc[pd.isna(lab), "j"] = np.nan
    hum = hum.dropna(subset=["j"])
    if hum.empty:
        return np.nan, np.nan, np.nan, 0
    # Difference of two means over the same rows: bootstrap the per-item sums jointly.
    codes, _ = pd.factorize(hum["item_id"])
    n_items = codes.max() + 1
    js = np.bincount(codes, weights=hum["j"], minlength=n_items)
    hs = np.bincount(codes, weights=hum["h"], minlength=n_items)
    cnt = np.bincount(codes, minlength=n_items).astype(float)
    w = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=B)
    reps = (w @ js - w @ hs) / (w @ cnt)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float((js.sum() - hs.sum()) / cnt.sum()), lo, hi, n_items


def main():
    rng = np.random.default_rng(0)
    h = load_humans()
    j = load_judges()
    if j.empty:
        raise SystemExit("no judge outputs in data/judges/raw/")
    comb = combine_orders(j)
    judges = sorted(comb["judge"].unique())
    labels = {name: comb[comb["judge"] == name].set_index("item_id")["label"] for name in judges}
    from run_judges import load_items  # same folder

    items = load_items()
    longer = lengths(items)
    covered = set.intersection(*(set(v.index) for v in labels.values()))
    print(f"{len(judges)} judges; {len(covered)} items covered by all judges (of {items.shape[0]})\n")

    hh_all, hh_nt = human_human(h)
    rows = []
    for name, lab in labels.items():
        lab = lab[lab.index.isin(covered)]
        jl_df = lab.rename("label").reset_index()
        (a, alo, ahi), (b, blo, bhi), npairs = agreement_rows(h[h["item_id"].isin(covered)], jl_df, rng)
        row = {"judge": name, "agree": a, "agree_lo": alo, "agree_hi": ahi,
               "agree_no_ties": b, "agree_no_ties_lo": blo, "agree_no_ties_hi": bhi, "n_pairs": npairs,
               "tie_rate": float((lab == "tie").mean())}
        row["picks_longer"], _ = picks_longer(lab, longer)
        fd, flo, fhi, fn = family_delta(h, lab, rng)
        row.update(openai_minus_human=fd, openai_minus_human_lo=flo, openai_minus_human_hi=fhi, family_items=fn)
        if name in judges:
            d = comb[(comb["judge"] == name) & comb["item_id"].isin(covered)]
            raw = j[(j["judge"] == name) & j["item_id"].isin(covered)]
            row["consistency"] = float((d["ab"] == d["ba"]).mean())
            nontie = raw[raw["verdict"].isin(["A", "B"])]
            row["primacy"] = float((nontie["verdict"] == "A").mean())
            row["tie_rate_single"] = float((raw["verdict"] == "C").mean())
            row["unparsed"] = int(raw["verdict"].isna().sum())
        rows.append(row)
    hum_lab = h[h["item_id"].isin(covered)]
    rows.append({"judge": "humans", "agree": hh_all, "agree_no_ties": hh_nt,
                 "tie_rate": float((hum_lab["label"] == "tie").mean()),
                 "picks_longer": picks_longer(hum_lab.set_index("item_id")["label"], longer)[0]})
    summary = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RES / "judges_summary.csv", index=False)
    cols = ["judge", "agree", "agree_no_ties", "consistency", "primacy", "tie_rate", "picks_longer",
            "openai_minus_human", "openai_minus_human_lo", "openai_minus_human_hi"]
    print("Agreement with humans, position, ties, length, family preference")
    print(summary[[c for c in cols if c in summary]].round(3).to_string(index=False))

    print("\nUpsets: agreement with a human who picked the weaker model")
    ups = upset_table(h[h["item_id"].isin(covered)], comb[comb["item_id"].isin(covered)], judges)
    ups.to_csv(RES / "judges_upsets.csv", index=False)
    print(ups.pivot(index="comparator", columns="comparator_ties", values="agreement").round(3).join(
        ups[ups["comparator_ties"] == "included"].set_index("comparator")["n"]).to_string())

    # Position effects from judgelab.pairwise (verdicts as shown: A = first slot).
    shown = j[j["item_id"].isin(covered)].assign(choice=lambda d: d["verdict"].map({"A": "a", "B": "b", "C": "tie"}))
    pos = jl.order_consistency(shown.dropna(subset=["choice"]), rater_col="judge")
    pos.to_csv(RES / "judges_position.csv")
    print("\nPosition effects (judgelab.order_consistency)")
    print(pos.round(3).to_string())

    # Panel: humans + all current judges (order-combined labels).
    long = pd.concat([h[h["item_id"].isin(covered)][["item_id", "judge", "label"]].rename(columns={"judge": "annotator"}),
                      comb[comb["item_id"].isin(covered)][["item_id", "judge", "label"]].rename(columns={"judge": "annotator"})])
    kinds = {a: (jl.LLM if a in judges else jl.HUMAN) for a in long["annotator"].unique()}
    families = {a: ("openai" if a.startswith("gpt") else "anthropic") for a in judges}
    ann = jl.Annotations.from_long(long, classes=["model_a", "model_b", "tie"], kinds=kinds)
    ds = jl.dawid_skene(ann)
    anchored = jl.anchored_dawid_skene(ann, families=families)
    stats = pd.concat({"dawid_skene": ds.annotator_stats.loc[judges],
                       "anchored": anchored.annotator_stats.loc[judges]}, axis=1)
    stats.to_csv(RES / "judges_panel_ds.csv")
    print("\nPanel (humans + judges): plain vs. human-anchored Dawid-Skene, judge rows")
    print(stats.xs("est_accuracy", axis=1, level=1).join(
        ds.annotator_stats.loc[judges, "agreement_with_humans"]).round(3).to_string())

    dep = jl.dependence_check(anchored, families=families)
    dep.to_csv(RES / "judges_dependence.csv", index=False)
    print("\nJudge dependence beyond conditional independence (anchored fit)")
    print(dep.round(3).to_string(index=False))

    # Effective number of independent judges (Kish design effect on error
    # correlations), against two human references.
    rows = []
    for name, ref in [("unanimous_2plus_humans", jl.human_reference(ann, min_humans=2)),
                      ("any_human_unanimous", jl.human_reference(ann, min_humans=1))]:
        for panel, members in [("all_7", judges),
                               ("openai_4", [j for j in judges if families[j] == "openai"]),
                               ("anthropic_3", [j for j in judges if families[j] == "anthropic"])]:
            eff = jl.effective_judges(ann, reference=ref, judges=members, n_boot=1000)
            rows.append({"reference": name, "panel": panel, "n_judges": eff.n_judges, "n_items": eff.n_items,
                         "mean_error_corr": eff.mean_error_corr, "n_eff_kish": eff.n_eff_kish,
                         "ci_lo": eff.ci[0], "ci_hi": eff.ci[1], "n_eff_eigen": eff.n_eff_eigen})
    eff_df = pd.DataFrame(rows)
    eff_df.to_csv(RES / "judges_effective_n.csv", index=False)
    print("\nEffective number of independent judges")
    print(eff_df.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
