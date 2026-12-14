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
- Dawid-Skene needs redundancy. With only 1-2 labels per item it can collapse
  a class and do worse than majority vote (see MT-Bench below). It warns when
  that happens; try `diag_prior=2..10`, `one_coin=True`, or majority vote.
- Rubric scores are treated as unordered classes in aggregation. Only the
  agreement metrics use the ordering.

## Pairwise comparisons (`judgelab.pairwise`)

Several raters per pair: who is right, and which judges have position bias?

```python
from judgelab.pairwise import pair_annotations, position_bias

ann = pair_annotations(df)   # pair_id, rater, choice in {"a", "b"} as displayed
ds = jl.dawid_skene(ann)
ds.consensus                 # which response is better
position_bias(ds)            # P(says a | b better) - P(says b | a better)
```

On synthetic data (`examples/position_bias_demo.py`), a judge that picks slot
"a" half the time regardless comes out first at 0.41; unbiased raters land
between 0.00 and 0.09. They aren't exactly 0, because consensus errors leak
into their estimates, so treat anything under ~0.1 as noise.

## Results on public datasets

Scripts in `experiments/` (`uv run --group experiments python experiments/<script>.py`).

**Crowdsourcing benchmarks with gold labels** (`crowd_gold.py`), accuracy vs gold:

| | relevance-2 | relevance-5 | NIST TREC |
|---|---|---|---|
| labels / workers | 476k / 7,138 | 1.09M / 1,273 | 98k / 766 |
| majority vote | 0.768 | 0.731 | 0.514 |
| judgelab Dawid-Skene | **0.812** | **0.742** | 0.609 |
| crowd-kit Dawid-Skene (reference) | 0.809 | 0.741 | **0.614** |

**MT-Bench human judgments** (`mt_bench.py`): 65 expert humans and GPT-4 on
the same pairwise comparisons.

- Reproduces the paper's agreement numbers: GPT-4 vs human 67.3% (paper 66%),
  human vs human 64.6% (63%); without ties 85.6% (85%) and 82.3% (81%).
- When a human picks the usually-weaker model, a second human agrees 53% of
  the time but GPT-4 only 33% (259 pairs): GPT-4 under-calls upsets.
- Nothing beats majority vote at predicting a held-out human's label (0.68).
  Most items have one or two labels, so there is little to aggregate, and
  Dawid-Skene without a prior collapses the "tie" class (0.55).

## Related

Confident learning for fine-tuning data (flipped preference pairs, etc.) lives
in [cleantune](https://github.com/mturk24/cleantune).

## Development

```
uv sync
uv run pytest
```

## License

Apache-2.0. See [LICENSE](LICENSE).
