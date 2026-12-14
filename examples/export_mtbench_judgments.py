"""Export current LLM judges' MT-Bench verdicts to a small CSV that ships with the repo.

Reads the raw judge outputs written by experiments/judges/run_judges.py
(data/judges/raw/<judge>.jsonl, gitignored because they contain full response
and reasoning text) and writes examples/data/mtbench_judge_verdicts.csv.gz with
one row per (item, judge, display order):

    item_id, question_id, model_a, model_b, turn, judge, order, verdict, label

- order:   "ab" = MT-Bench's model_a was shown as Assistant A, "ba" = swapped.
- verdict: the judge's choice as shown: "A" (first slot), "B" (second), "C" (tie);
           empty if the verdict could not be parsed.
- label:   the verdict mapped back to MT-Bench's canonical model_a / model_b / tie.

No prompt, response, or reasoning text is exported. Failed API calls are
dropped; if a call was retried, the last successful attempt is kept.

uv run python examples/export_mtbench_judgments.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "judges" / "raw"
OUT = ROOT / "examples" / "data" / "mtbench_judge_verdicts.csv.gz"
COLS = ["item_id", "question_id", "model_a", "model_b", "turn", "judge", "order", "verdict", "label"]


def main() -> None:
    frames = []
    for f in sorted(RAW.glob("*.jsonl")):
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        d = pd.DataFrame(rows)
        d = d[d["error"].isna()].drop_duplicates(["item_id", "order"], keep="last")
        frames.append(d[["item_id", "judge", "order", "verdict", "label"]])
    if not frames:
        raise SystemExit(f"no judge outputs in {RAW}")
    out = pd.concat(frames, ignore_index=True)
    key = out["item_id"].str.split("|", expand=True)
    out["question_id"] = key[0].astype(int)
    out["model_a"], out["model_b"] = key[1], key[2]
    out["turn"] = key[3].astype(int)
    out = out[COLS].sort_values(["judge", "question_id", "model_a", "model_b", "turn", "order"], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, compression={"method": "gzip", "mtime": 0})
    per_judge = out.groupby("judge").agg(rows=("item_id", "size"), items=("item_id", "nunique"),
                                         unparsed=("verdict", lambda v: int(v.isna().sum())))
    print(per_judge.to_string())
    print(f"wrote {len(out):,} rows to {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
