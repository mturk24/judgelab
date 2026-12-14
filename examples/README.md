# Examples

Executed notebooks showing judgelab on public data. Each ends with a "Run
this on your own data" section.

| Notebook | What it shows | Data |
|---|---|---|
| [`00_bring_your_own_data.ipynb`](00_bring_your_own_data.ipynb) | Input formats (long, wide, pairwise with display order), `classes` / `kinds` / gold / families, common pitfalls, and a decision guide mapping questions to functions | inline template + `judgelab.simulate` |
| [`01_annotator_quality.ipynb`](01_annotator_quality.ipynb) | Many human annotators: agreement, majority vote vs. Dawid-Skene, per-annotator accuracy checked against gold, spammers, confusion matrices, review queue, when DS helps | NIST TREC 2010 relevance (crowd-kit) |
| [`02_llm_judge_quality.ipynb`](02_llm_judge_quality.ipynb) | Seven current LLM judges vs. expert humans: agreement, position bias, ties, upsets, plain vs. anchored Dawid-Skene, judge dependence by model family | MT-Bench human judgments + `data/mtbench_judge_verdicts.csv.gz` |
| [`03_judge_plus_human_subset.ipynb`](03_judge_plus_human_subset.ipynb) | One judge on every item, humans on 5-20%: judge-only vs. Rogan-Gladen vs. PPI++ vs. humans-only estimates with intervals, and the Alternative Annotator Test | MT-Bench + one judge from the same CSV |

`position_bias_demo.py` is a short script version of the single-order
position-bias check (`uv run python examples/position_bias_demo.py`).

## Running

From the repository root:

```
uv run --group examples jupyter lab examples/
```

or re-execute every notebook in place:

```
uv run --group examples jupyter nbconvert --to notebook --execute --inplace examples/0*.ipynb
```

Each notebook runs in under 15 seconds once its data is downloaded. The
crowd-kit and MT-Bench data download on first run into `data/` (gitignored).

## Judge verdicts file

`data/mtbench_judge_verdicts.csv.gz` holds the verdicts of seven LLM judges
(gpt-6.3-astra, gpt-6.2-sol, gpt-6.1-terra, gpt-6-luna, claude-opus-5-5,
claude-sonnet-5-5, claude-haiku-5-5) on all 2,396 human-labeled MT-Bench
comparisons, each in both display orders, using the MT-Bench paper's pairwise
prompt. One row per (item, judge, order): `item_id, question_id, model_a,
model_b, turn, judge, order, verdict, label`. It contains verdict letters
only, no response or reasoning text. It was produced by
`experiments/judges/run_judges.py` and exported with
`examples/export_mtbench_judgments.py`, which you can rerun after collecting
new judge outputs.
