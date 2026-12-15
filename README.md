# judgelab

Audit LLM-judge evaluations against human labels. The target setting is the
common one: an LLM judge (or several) scores every item, and humans label a
5-15% subset. judgelab answers, in one place:

- What is the consensus label, without letting a high-volume judge define
  the truth it is scored against? (`dawid_skene`, `anchored_dawid_skene`)
- Do some judges make the *same* mistakes, and how many independent judges
  is the panel really worth? (`dependence_check`, `effective_judges`)
- What is the pass rate / mean score, corrected with the human subset, with
  a confidence interval? (`rogan_gladen`, `ppi_mean`)
- Can the judge replace the human annotators? (`alt_test`)
- Position bias, order consistency, and whether the judge backs humans who
  pick the underdog (`judgelab.pairwise`)

The `crowdlab` wrapper uses [cleanlab](https://github.com/cleanlab/cleanlab).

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

ds = jl.dawid_skene(ann)        # no model needed; diag_prior="auto" by default
ds.consensus                    # consensus label per item
ds.quality                      # P(consensus is right); low = send to review
ds.flagged(threshold=0.7)       # worst items with every label they got
ds.annotator_stats              # est_accuracy, agreement_with_humans, ...
ds.confusion["gpt_judge"]       # P(judge says j | truth is k): exposes leniency

jl.krippendorff_alpha(ann, level="ordinal")
jl.pairwise_agreement(ann)

# Human-anchored: judges are calibrated against the humans, not themselves.
families = {"gpt_judge": "openai", "claude_judge": "anthropic"}
anc = jl.anchored_dawid_skene(ann, families=families)   # gold= clamps known items
jl.dependence_check(anc, families=families)   # judge pairs agreeing beyond independence
jl.effective_judges(ann).n_eff_kish            # panel's worth in independent judges
```

### Which method

| Method | Needs | Use when |
|---|---|---|
| `majority_vote` | nothing | baseline; best when items have only 1-2 labels |
| `dawid_skene` | nothing | several labels per item. Learns a per-annotator confusion matrix, so a judge that is lenient only on `fail` items is down-weighted only there |
| `anchored_dawid_skene` | human labels and/or gold items | judges label everything, humans a subset. Judge confusions are fit only against the human-anchored posterior; `families` down-weights judges sharing a base model |
| `crowdlab` | out-of-sample `pred_probs` | you have a model signal independent of the annotators |

`diag_prior="auto"` (the default) sets Dawid-Skene's diagonal prior from the
redundancy: about 0.25 pseudocounts at 5 labels per item, up to 20 when items
have one label each (`jl.auto_diag_prior`). Below 2 labels per item on
average `dawid_skene` warns and recommends majority vote.

`dependence_check(result)` compares each judge pair's observed agreement with
what the fitted model predicts if their errors were independent (using each
item's posterior from the *other* annotators), with a parametric-bootstrap
p-value. Run it on an anchored result: plain Dawid-Skene absorbs a correlated
group's agreement into inflated accuracies, so the group looks independent
and the honest judges look correlated.

`effective_judges(ann)` turns error overlap into one number: how many
independent judges the panel is worth. A judge is wrong on an item when it
differs from a reference (gold, or by default items where 2+ humans agree,
`human_reference`). With mean pairwise error correlation rho, n judges are
worth `n / (1 + (n - 1) * rho)` (Kish's design effect; also reported: an
eigenvalue version and a bootstrap CI). It counts every reason judges fail
together, including items that are hard for everyone, so it describes how
much a vote over the panel can gain; `dependence_check` is the test for
dependence beyond what the confusion matrices explain.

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

Dawid-Skene recovers every annotator's true accuracy within 0.02 and recovers
the lenient judge's bias (estimated P(pass | fail) 0.59 vs 0.63 true).
Krippendorff's alpha matches the `krippendorff` reference package exactly.

### Limits

- All the Dawid-Skene variants assume each annotator's errors depend only on
  the true class. Judges that share a failure mode (same base model, same
  prompt) violate this and get over-trusted. `dependence_check` finds them;
  `families=` in `anchored_dawid_skene` is a crude correction (each family
  counts as about one vote), and it costs accuracy when the family's judges
  are in fact independent (see the simulation below).
- Anchored judge accuracies are measured against the humans. When humans are
  noisy and rarely overlap, their own noise can't be estimated, and judge
  accuracies come out somewhat low (by about 0.03 in the simulation below).
- Dawid-Skene needs redundancy. With 1-2 labels per item, use majority vote.
  "auto" reduces class collapse but does not prevent it: with exactly one
  label per item, or many low-volume and constant labelers, a class can
  still collapse. `dawid_skene` warns when that happens.
- Rubric scores are treated as unordered classes in aggregation. Only the
  agreement metrics use the ordering.

## Metrics from a judge plus a human subset (`judgelab.calibrate`)

```python
# Binary pass/fail: judge verdicts on the test items, plus judge and human
# verdicts on a separate human-labeled calibration set.
est = jl.rogan_gladen(judge_test, judge_cal, human_cal)
est.estimate, est.ci_low, est.ci_high, est.naive

# Any binary or numeric metric: human and judge on the labeled items, judge on the rest.
est = jl.ppi_mean(y_human, y_judge, y_judge_unlabeled)   # PPI++ (power-tuned lambda)

# Can the judge replace the annotators? (needs items with >= 2 humans)
res = jl.alt_test(ann, "gpt_judge", epsilon=0.15)
res.winning_rate, res.passed, res.per_annotator
```

- `rogan_gladen`: corrects the judge's pass rate with its sensitivity and
  specificity on the calibration set (Rogan & Gladen 1978). The interval is
  Lang & Reiczigel's (2014) adjusted Wald interval, as written in Lee et al.
  (2025, arXiv:2511.21140), and accounts for both the test and calibration
  sample sizes.
- `ppi_mean`: prediction-powered inference (Angelopoulos et al. 2023) with
  PPI++'s variance-minimizing lambda; `lam=1` is plain PPI, `lam=0` the
  human-only mean. Never (asymptotically) wider than the human-only interval.
- `alt_test`: the Alternative Annotator Test (Calderon et al., ACL 2025):
  leave-one-human-out, epsilon margin, one-sided paired t-tests,
  Benjamini-Yekutieli FDR, pass at winning rate >= 0.5. Simplification:
  humans with fewer than `min_instances` (30) usable items are dropped
  rather than tested with Wilcoxon.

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

If each rater judged a pair in both display orders (rows `item_id, rater,
order in {"ab", "ba"}, choice` as shown), no consensus is needed:

```python
from judgelab.pairwise import order_consistency, swapped_annotations, upset_agreement

order_consistency(df)        # consistency, primacy_rate, position_bias, tie_rate per rater
ann = swapped_annotations(df, inconsistent="tie")   # MT-Bench convention

# When a human picks the weaker model, does the judge agree as often as a second human?
# rows: item_id, rater, model_a, model_b, choice in {"a", "b", "tie"}
upset_agreement(pairs, judges="gpt4", strength=["llama", "vicuna", "gpt-4"], min_gap=0)
```

## Results on public datasets

Scripts in `experiments/` (`uv run --group experiments python experiments/<script>.py`).

**Crowdsourcing benchmarks with gold labels** (`crowd_gold.py`), accuracy vs gold
(judgelab DS with the default `diag_prior="auto"`):

| | relevance-2 | relevance-5 | NIST TREC |
|---|---|---|---|
| labels / workers | 476k / 7,138 | 1.09M / 1,273 | 98k / 766 |
| majority vote | 0.768 | 0.731 | 0.514 |
| judgelab Dawid-Skene | **0.812** | **0.742** | 0.610 |
| crowd-kit Dawid-Skene (reference) | 0.809 | 0.741 | **0.614** |

**MT-Bench human judgments** (`mt_bench.py`): 65 expert humans and GPT-4 on
the same pairwise comparisons.

- Reproduces the paper's agreement numbers: GPT-4 vs human 67.3% (paper 66%),
  human vs human 64.6% (63%); without ties 85.6% (85%) and 82.3% (81%).
- Upsets (`upset_agreement`, strength order from human win rates): when a
  human picks the weaker model, a second human agrees 37.2% of the time
  (360 pairs) and GPT-4 33.3% (147, scored on the same upsets); counting
  only non-tie comparators, 49.3% (272) vs 45.8% (107). GPT-4 under-calls
  upsets by about 4 points. (Scoring GPT-4 on every upset, including ones no
  second human saw, gives 29.5% / 39.3%, but that compares different items;
  `upset_agreement` now matches them by default.)
- Nothing beats majority vote at predicting a held-out human's label. Most
  items have one or two labels, so there is little to aggregate:

| held-out human label, 20 hold-outs | accuracy |
|---|---|
| majority vote, humans + GPT-4 | **0.682** |
| Dawid-Skene, humans (auto) | 0.677 |
| anchored Dawid-Skene, humans + GPT-4 | 0.677 |
| majority vote, humans | 0.677 |
| Dawid-Skene, humans + GPT-4 (auto) | 0.670 |
| GPT-4 alone | 0.668 |
| Dawid-Skene, humans (`diag_prior=0`) | 0.554 |
| Dawid-Skene, humans + GPT-4 (`diag_prior=0`) | 0.449 |

**Current LLM judges on MT-Bench** (`judges/run_judges.py`, `judges/analyze_judges.py`):
seven judges re-graded the 2,396 human-labeled MT-Bench pairs in both display
orders, with the paper's pairwise prompt at medium reasoning effort (December
2026; 33,544 calls, $203). The judges are current, but the answers being
judged are MT-Bench's 2023 model outputs. Results on the 2,391 pairs where every
judge returned a parseable verdict (verdicts that flip with display order
count as ties, as in the paper):

| judge | agrees with humans | without ties | order-consistent | picks first slot | ties | picks longer | anchored DS accuracy |
|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | **0.699** | 0.856 | **0.944** | 0.498 | 0.118 | 0.690 | **0.822** |
| claude-haiku-5-5 | 0.690 | 0.859 | 0.905 | 0.507 | 0.136 | 0.697 | 0.804 |
| claude-sonnet-5-5 | 0.686 | **0.866** | 0.938 | 0.503 | 0.109 | 0.697 | 0.806 |
| gpt-6.3-astra | 0.673 | 0.839 | 0.936 | 0.513 | 0.111 | 0.653 | 0.789 |
| gpt-6.2-sol | 0.653 | 0.827 | 0.913 | 0.529 | 0.125 | 0.648 | 0.763 |
| gpt-6-luna | 0.651 | 0.833 | 0.906 | 0.516 | 0.127 | 0.655 | 0.753 |
| gpt-6.1-terra | 0.641 | 0.814 | **0.944** | 0.501 | 0.090 | 0.635 | 0.750 |
| *human vs. human* | *0.646* | *0.823* | | | *0.233* | *0.693* | |

- The Claude judges agree with the experts more than one expert agrees with
  another (0.69-0.70 vs 0.646); the GPT judges are at about the human level
  (0.64-0.67; GPT-6.1 Terra slightly below). Each judge's 95% bootstrap
  interval is about ±0.017, so gaps under ~0.03 are not a ranking.
- Position bias is small (first-slot rate 0.50-0.53) and judges call ties
  about half as often as humans.
- Upsets: when a human picks the weaker 2023 model, the judges agree 44-50%
  of the time (non-tie comparators) against 49% for a second human, and
  40-45% vs 37% counting ties (same 248 upsets for every judge). The
  4-point under-calling measured for GPT-4 in 2023 is gone.
- Family preference: on GPT-4/GPT-3.5 vs Claude-v1 pairs, judges' OpenAI win
  rate minus humans' ranges from -0.06 (Haiku) to +0.05 (Astra); every 95%
  interval includes zero.
- The judges are not independent of each other: every pair agrees more than
  the anchored model predicts (`dependence_check`), most within a family
  (excess 0.19-0.23 among the GPT judges, 0.14-0.17 among Claude judges,
  0.12-0.16 across families). Plain Dawid-Skene therefore over-trusts all of
  them (estimated accuracy 0.85-0.89); the anchored fit gives 0.75-0.82.
- Effective number of judges (`effective_judges`): on the 479 items where 2+
  humans agree, the judges' errors have mean pairwise correlation 0.67, so
  all 7 are worth about **1.4 independent judges** (95% CI 1.31-1.51;
  eigenvalue estimate 1.9). The 4 GPT judges are worth 1.2 and the 3 Claude
  judges 1.2. Using every item with unanimous human labels (2,109) gives
  1.3. This includes items that are hard for every judge, so it measures how
  little a larger panel adds, not how much the judges copy each other.

**Diagonal prior** (`diag_prior_grid.py`; accuracy vs gold, or vs the held-out
human label on MT-Bench):

| | labels/item | diag=0 | 1 | 5 | 10 | 20 | auto (value) | MV |
|---|---|---|---|---|---|---|---|---|
| relevance-2 | 4.8 | **0.812** | 0.809 | 0.787 | 0.767 | 0.738 | **0.812** (0.26) | 0.768 |
| relevance-5 | 3.0 | **0.742** | **0.742** | 0.741 | 0.740 | 0.738 | **0.742** (0.84) | 0.731 |
| NIST TREC | 4.8 | 0.609 | 0.610 | 0.610 | 0.603 | 0.600 | **0.610** (0.23) | 0.514 |
| MT-Bench humans | 1.1 | 0.554 | 0.623 | 0.665 | 0.677 | **0.677** | **0.677** (20) | 0.677 |
| MT-Bench + GPT-4 | 1.4 | 0.449 | 0.581 | 0.674 | 0.670 | 0.676 | 0.670 (9.9) | **0.682** |

"auto" is within 0.006 of the best fixed value on each dataset, but the
rule was tuned on these same five, so treat it as a sensible default, not a
validated one.

**Correlated judges, synthetic** (`anchored_sim.py`): 2,000 binary items, 5
judges on every item (three from one family, accuracy 0.75 each, sharing a
label on a fraction rho of items; one at 0.80; one lenient), 3 humans (0.90)
on 5% each. Mean over 20 seeds:

| consensus accuracy | rho = 0 | 0.3 | 0.6 |
|---|---|---|---|
| majority vote | 0.912 | 0.865 | 0.823 |
| Dawid-Skene (auto) | **0.914** | 0.853 | 0.791 |
| anchored Dawid-Skene | 0.909 | 0.867 | 0.829 |
| anchored + `families` | 0.881 | **0.875** | **0.876** |

At rho = 0.6, Dawid-Skene overestimates the correlated judges' accuracy by
0.17 and underestimates the others by about 0.1; anchored estimates are
within 0.05 of the truth for every judge (biased low by human noise).
`dependence_check` on the anchored fit puts the three within-family pairs at
excess agreement 0.24-0.27, against 0.02-0.04 for cross-family pairs; on the
plain DS fit it misses them entirely.

## Related work and how judgelab differs

- [crowd-kit](https://github.com/Toloka/crowd-kit): many more crowdsourcing
  aggregators (Dawid-Skene, GLAD, MACE, ...), treating all annotators alike.
  judgelab's DS matches its DS on the benchmarks above.
- [cleanlab](https://github.com/cleanlab/cleanlab) CROWDLAB: consensus and
  annotator quality from a model's `pred_probs` plus labels; wrapped here as
  `crowdlab`.
- [judgepanel](https://github.com/mohammadi-hadi/judgepanel), the closest
  project: Dawid-Skene over judge panels without gold labels, plus a
  `dependence_check` of its own (four panel-level goodness-of-fit tests:
  bivariate residuals, pattern G², tetrads, drop-one refits), an audit of
  the fit against a small gold set, and PPI-rectified estimates. Its checks
  ask whether the panel as a whole fits; judgelab's tests each judge pair
  (excess agreement, by family), builds the truth from humans inside the
  fit rather than auditing afterwards, and targets mixed human + LLM panels.
  [judgekit](https://github.com/mohammadi-hadi/judgekit): bias probes for
  LLM judges (position, verbosity, self-preference, calibration, stability)
  with bootstrap CIs.
- [judgekit-llm](https://github.com/abdulmunimjemal/judgekit) (a different
  project): calibrating and monitoring a judge against a human set, the same
  bias correction as `rogan_gladen` (Lee et al. 2025).
- Alt-Test ([Calderon et al. 2025](https://arxiv.org/abs/2501.10970)) and
  PPI / PPI++ (reference implementation:
  [ppi_py](https://github.com/aangelopoulos/ppi_py)): the procedures behind
  `alt_test` and `ppi_mean`.

Research on correlated judges:

- [Kim et al., ICML 2025](https://arxiv.org/abs/2506.07962): across 350+
  LLMs, models agree on about 60% of their errors, most among the more
  accurate models, and correlated errors distort LLM-as-a-judge scores.
- [Goel et al., ICML 2025](https://arxiv.org/abs/2502.04313): CAPA, an
  error-overlap similarity metric; judges favor models similar to
  themselves, and errors grow more similar as models get more capable.
- [Kohli 2026](https://arxiv.org/abs/2605.29800): nine judges from seven
  families are worth about two effective votes (Kish effective sample size
  from error correlations, checked with an eigenvalue estimate and a
  difficulty-stratified null). `effective_judges` uses the same design
  effect.
- [Hossain, Yousefi & Lim 2026](https://arxiv.org/abs/2609.22512): ten
  judges carry the information of about 3.5; ignoring shared errors changes
  significance conclusions in up to 28% of comparisons.
- [Kuai et al., COLM 2026](https://arxiv.org/abs/2604.07650): a
  null-model audit of behavioral dependence across 18 LLMs, and reweighting
  verifier ensembles by inferred independence.
- [Balasubramanian et al. 2026](https://arxiv.org/abs/2601.22336):
  aggregation that models judge dependence with Ising models instead of
  assuming it away. `families=` in `anchored_dawid_skene` is a much cruder
  correction (a composite likelihood that counts each family as about one
  vote).

judgelab's own part is the combination for the judge-everywhere,
humans-on-a-subset setting: human-anchored aggregation, judge dependence
checks, and corrected metric estimates, sharing one `Annotations` container.

## Development

```
uv sync
uv run pytest
```

## License

Apache-2.0. See [LICENSE](LICENSE).
