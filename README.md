# judgelab

Aggregate and audit labels from LLM judges and human annotators, and (planned)
find noisy examples in fine-tuning data with confident learning. Built on
[cleanlab](https://github.com/cleanlab/cleanlab).

## Judge aggregation

Give it one row per (item, annotator, label), with humans and LLM judges mixed
and humans labeling only a subset:

```python
import judgelab as jl

ann = jl.Annotations.from_long(
    df,                                   # columns: item_id, annotator, label
    classes=["fail", "partial", "pass"],  # fixes order; needed for ordinal metrics
    kinds={"alice": jl.HUMAN, "bob": jl.HUMAN, "gpt_judge": jl.LLM, "claude_judge": jl.LLM},
)

ds = jl.dawid_skene(ann)        # no model needed
ds.consensus                    # consensus label per item
ds.quality                      # P(consensus is right); low = send to review
ds.flagged(threshold=0.7)       # worst items with every label they got
ds.annotator_stats              # est_accuracy, agreement_with_humans, ...
ds.confusion["gpt_judge"]       # P(judge says j | truth is k): exposes leniency

jl.krippendorff_alpha(ann, level="ordinal")
jl.pairwise_agreement(ann)
```

### Which method

| Method | Needs | Use when |
|---|---|---|
| `majority_vote` | nothing | baseline |
| `dawid_skene` | nothing | default. Learns a per-annotator confusion matrix, so a judge that is lenient only on `fail` items is down-weighted only there |
| `crowdlab` | out-of-sample `pred_probs` | you have a model signal independent of the annotators |

Ways to get `pred_probs` for CROWDLAB (`judgelab.pred_probs`):

- `from_embeddings(ann, X)`: cross-validated logistic regression on item
  embeddings, trained on majority-vote labels.
- `from_judge_logprobs(ann, rows)`: one judge's logprobs over the score
  tokens. **Remove that judge from the annotators first**
  (`ann.select([...])`), or its vote is counted twice.

Never build `pred_probs` from the annotators' own vote shares, for the same
reason.

`annotator_stats` columns:

- `est_accuracy` (Dawid-Skene): expected accuracy against the inferred truth.
- `agreement_with_consensus`: inflated for annotators that dominate the consensus.
- `agreement_with_others`: leave-one-out plurality of the other annotators.
- `agreement_with_humans`: the same, against human annotators only. This is
  the number to quote when validating an LLM judge.

### Sanity check on synthetic data

The tests simulate 3 sparse humans (30% coverage), a strong judge, a judge that
says "pass" 60% of the time when it shouldn't, and a weak judge
(`judgelab.simulate`). Accuracy of the consensus against the planted truth:

| | accuracy |
|---|---|
| majority vote | 0.823 |
| Dawid-Skene | 0.887 |
| CROWDLAB (embedding pred_probs) | 0.902 |

Dawid-Skene recovers every annotator's true accuracy within 0.06 and recovers
the lenient judge's bias (estimated P(pass | fail) 0.59 vs 0.63 true).
Krippendorff's alpha matches the `krippendorff` reference package exactly.

### Limits

- Assumes each annotator's errors depend only on the true class, not on the
  item. Judges that share a failure mode (same base model, same prompt) look
  like independent agreement and get over-trusted. Check `pairwise_agreement`
  for judge pairs that agree with each other far more than with humans.
- Dawid-Skene can converge to a bad solution when most annotators are worse
  than chance; it starts from majority vote to avoid this.
- Rubric scores are treated as unordered classes in aggregation. Only the
  agreement metrics use the ordering.

## Roadmap: confident learning for fine-tuning

```
src/judgelab/
├── annotations.py      ✅ item x annotator matrix, long/wide IO
├── aggregate.py        ✅ majority vote, Dawid-Skene, CROWDLAB
├── agreement.py        ✅ Krippendorff's alpha, pairwise kappa
├── pred_probs.py       ✅ embeddings CV, judge logprobs
├── simulate.py         ✅ synthetic panels with known truth
└── finetune/           ⬜ planned
    ├── folds.py        K-fold LoRA training, out-of-fold label-token probs
    ├── classify.py     find_label_issues on classification-style fine-tunes
    ├── preference.py   flipped-pair detection for DPO/RLHF data (K=2);
    │                   CROWDLAB when pairs have multiple raters
    └── sft.py          held-out loss outliers + Datalab near-duplicates
                        (a heuristic, not confident learning)
```

## Development

```
uv sync
uv run pytest
```
