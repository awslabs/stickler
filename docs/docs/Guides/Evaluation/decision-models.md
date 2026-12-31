---
title: Evaluating Decision Models
description: "Score decision models, and choose the confidence at which to accept their answers."
---

# Evaluating Decision Models

A decision model answers a typed question with a probability distribution instead of free text. Strands Decider, OpenJev and Jev speak the [System One](https://docs.typesafe.ai/primitives) format, built on three question types: **Choice** (one option out of a set), **Score** (a level on an ordered scale) and **Noul** (yes or no).

Stickler scores those answers against your gold labels. It answers the deployment question first: if you accept every decision above a confidence threshold and escalate the rest, how much is handled automatically, and how much of that is wrong. Correctness and calibration explain the answer. For a runnable walkthrough on 100 support tickets, see [`Evaluate_A_Decider_Model.ipynb`](https://github.com/awslabs/stickler/blob/dev/examples/notebooks/Evaluate_A_Decider_Model.ipynb).

!!! warning "Experimental"
    `stickler.decisions` and `stickler.integrations.systemone` are experimental. Their names and result keys may change in a minor release.

## The questions are the schema

Pass the `questions` dict you send the model to `model_from_questions`. Each question id becomes a field; `type` sets the field kind and `criteria` the options (Choice) or levels, lowest first (Score).

```python
from stickler.integrations.systemone import model_from_questions, from_systemone

questions = {
    "queue": {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"billing": None, "sales": None, "retail": None}},
    "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
    "severity": {"type": "score", "instructions": "How severe is it?",
                 "criteria": ["low", "medium", "high"]},
}
Triage = model_from_questions(questions, weights={"queue": 2.0})

pred = Triage.from_json(from_systemone(response))   # response: the System One response dict
```

Questions may be wire dicts or `typesafe_sdk` objects; neither `typesafe_sdk` nor `strands-decider` is a dependency. `weights` is the only Stickler-specific input, and a weight for an unknown question raises `ValueError`. `from_systemone` returns the response's `answers` unchanged.

To declare the model by hand, use `Choice`, `Score` and `Noul` from `stickler.decisions`. They take the same `criteria` shapes, and this class scores identically to the one above:

```python
from typing import Optional
import stickler
from stickler import StructuredModel
from stickler.decisions import Choice, Noul, Score

class Triage(StructuredModel):
    queue: Optional[str] = Choice(criteria={"billing": None, "sales": None, "retail": None}, weight=2.0)
    urgent: Optional[bool] = Noul()
    severity: Optional[int] = Score(criteria=["low", "medium", "high"])
```

Decision fields mix freely with ordinary `ComparableField`s. `to_json_schema()` records each one's question under `x-aws-stickler-decision`, and `to_stickler_config()` records it under `decision`, with the same content. `from_json_schema()` and `model_from_json()` rebuild the decision field from it. In a hand-written config, `decision` stands in for a comparator, the field's `type` must be its answer type (`str` for Choice, `int` for Score, `bool` for Noul), a `default` must be one of its answers, `required` works as it does on any field, and `alias` is refused, as it is in Python:

```json
"urgent": {"type": "bool", "decision": {"type": "noul", "on_invalid": "missing"}}
```

In a JSON Schema, a decision property's `type` must likewise import as its answer type (`string`, `integer` or `boolean`, alone or with `null`), so an `enum`, a `const` or a `format` such as `date-time` makes `from_json_schema()` raise `ValueError`.

## Gold labels

| Type | Gold value |
|---|---|
| Choice | an option key: `"billing"` |
| Score | a level number from 0: `1` for `"medium"` |
| Noul | `True` or `False` |
| any | `None`: the question was not asked for this document |

A value that is not one of the question's answers, gold or predicted, raises a pydantic `ValidationError` when the model is built:

```python
Triage(queue="retail2")
```

```
ValidationError: 1 validation error for Triage
queue
  Value error, 'retail2' is not an option of this Choice question; options are ['billing', 'sales', 'retail'] [type=value_error, input_value='retail2', input_type=str]
```

A Score of `5` on three levels raises the same way (`Level 5 is outside 0..2`).

## Answers

The predicted side of `Triage.from_json(...)` is a System One answer object per field:

```python
{"queue": {"type": "choice", "probabilities": {"billing": 0.77, "sales": 0.12, "retail": 0.11}},
 "urgent": {"type": "noul", "noul": 0.86},
 "severity": {"type": "score", "probabilities": {"0": 0.20, "1": 0.57, "2": 0.23}}}
```

- **Only `probabilities` (Choice, Score) or `noul` is read.** `choice`, `score`, `confidence` and `legend` may be present and are ignored. The predicted answer is the argmax, in question order on ties; a Noul is yes when `noul >= 0.5`.
- **Confidence is the probability of the predicted answer**: the top value in `probabilities`, or `max(p, 1 - p)` for a Noul. An answer's own `confidence` field measures how peaked the distribution is, not P(correct), so it is never used. The same value feeds `res.confidence_metrics`.
- **Score keys** may be level numbers (`"0"`) or level names (`"low"`). A key of ASCII digits is always a level number, so a level may be named after a number only if it is its own position: `Score(["2", "1", "0"])` raises. Level names must be unique, as Choice options must be: `Score(["low", "low", "high"])` raises.
- **A prediction must be an answer object.** A bare value such as `{"queue": "billing"}` has no probabilities to score, so the bulk evaluator rejects it (`AnswerError`, recorded in `res.errors`) rather than scoring it as a certain answer. With `on_invalid="missing"` it counts as rejected instead (see below).

`stickler.decisions.AnswerError` (a `ValueError`) is raised by `from_json` when an answer cannot be scored against its question:

```
AnswerError: field 'queue': question is 'choice' but the answer's type is 'noul'
AnswerError: field 'queue': probabilities are missing for ['retail']
AnswerError: field 'queue': probabilities sum to 0.900000, not 1
```

It also raises for an unknown option key, a probability outside 0 to 1, an unknown Score level, and the same answer given twice (`"0"` and `"low"`). Servers round each probability, so a sum off 1 by at most `max(0.01, 0.0005 × options)` is renormalised; a sum within 1e-9 of 1 is used as given.

One malformed answer raises for the whole document by default. To keep the document's other answers, set `on_invalid="missing"` on the field (`Choice(..., on_invalid="missing")`), or on every field with `model_from_questions(questions, on_invalid="missing")`. The malformed answer then scores as no answer, and `coverage` counts it as `rejected`, apart from answers that never came back. A rejected answer moves every metric exactly as a missing one does, and the bulk evaluator warns when a field has any, since a high share usually means the converter that builds the answers is broken. The HTML report shows the count beside coverage. Treat `on_invalid="missing"` as a safety net for the odd bad answer, not as a way to accept answers a converter cannot build.

An answer must give a probability for every option. Read every option at the source, for example by restricting generation to the option tokens (vLLM's `allowed_token_ids` with processed log-probs) or by scoring each option, which gives an exact distribution with nothing to fill. A top-k log-prob readout of the whole vocabulary leaves out options, and its leftover mass is mostly tokens that are not options, so splitting it evenly over the omitted options makes answers underconfident. If a fill is unavoidable, give each omitted option a small floor and renormalise, and keep in mind that the floor changes NLL and Brier:

```python
floor = 1e-6
raw = {o: top_k.get(o, floor) for o in options}
total = sum(raw.values())
probabilities = {o: p / total for o, p in raw.items()}
```

Leaving the omitted options out and relying on `on_invalid="missing"` instead would reject almost every top-k answer, since some small option always falls below the cut.

## Unasked vs missing

- **Unasked**: gold is `None`. The field is left out of every decision metric, the coverage denominator, and the document's `field_scores` and `overall_score`. An unasked nested model or list (with no unmatched scorable gold or extra predicted items) is likewise left out of `field_scores`; when nothing else in the document is scored, `compare_with()` and `EvalResult` mark the document `unscored=True` (keeping `overall_score=1.0` in 1.x for backwards compatibility) and `BulkStructuredModelEvaluator` excludes it from `weighted_overall_score`.
- **Missing**: gold exists but no answer came back (refused, errored, timed out). It counts as wrong for `accuracy`, is excluded from calibration and from `answered_accuracy`, and is counted in `coverage`.
- **Rejected**: an answer came back but could not be scored, on a field with `on_invalid="missing"`. It is treated like a missing answer, and counted separately in `coverage`.

```python
gold = Triage(queue="sales", urgent=True, severity=None)   # severity not asked
r = stickler.evaluate(gold, Triage.from_json({"queue": {"type": "choice", "probabilities": {"billing": 0.6, "sales": 0.3, "retail": 0.1}}}))
r.field_scores   # {'queue': 0.0, 'urgent': 0.0}
```

`queue` is wrong and `urgent` is missing; `severity` does not appear.

## Running the evaluator

The examples use four tickets; the fourth has no `queue` answer.

| ticket | gold `queue`, `urgent`, `severity` | `queue` P(billing, sales, retail) | `urgent` P(yes) | `severity` P(low, medium, high) |
|---|---|---|---|---|
| t1 | billing, True, 1 | 0.77, 0.12, 0.11 | 0.86 | 0.20, 0.57, 0.23 |
| t2 | sales, False, 0 | 0.60, 0.30, 0.10 | 0.30 | 0.70, 0.25, 0.05 |
| t3 | retail, True, 2 | 0.05, 0.05, 0.90 | 0.40 | 0.05, 0.55, 0.40 |
| t4 | billing, False, 1 | (missing) | 0.10 | 0.10, 0.30, 0.60 |

`BulkStructuredModelEvaluator` detects decision fields in `target_schema` and needs no configuration:

```python
from stickler import BulkStructuredModelEvaluator

ev = BulkStructuredModelEvaluator(target_schema=Triage)
for doc_id, gold, answers in tickets:
    ev.update(Triage(**gold), Triage.from_json(answers), doc_id=doc_id)
res = ev.compute()

q = res.decision_metrics["fields"]["queue"]
q["correctness"]["accuracy"]          # 0.5
q["correctness"]["answered_accuracy"] # 0.667
q["correctness"]["coverage"]          # {'ratio': 0.75, 'ok': 3, 'missing': 1, 'rejected': 0}
q["correctness"]["confusion"]         # {'billing': {'billing': 1, '(no answer)': 1}, 'sales': {'billing': 1}, 'retail': {'retail': 1}}
q["calibration"]["nll"]               # 0.524
```

Each `doc_id` is one document, the unit the confidence intervals resample. Passing the same `doc_id` twice is an error recorded in `res.errors`, and the repeat is left out of every count, because repeated runs of one item are not independent documents. To pool repeats, pass `accumulators=[DecisionAccumulator(Triage, repeated_doc_ids="group")]` (from `stickler.decisions`), which keeps every row of a `doc_id` in one document. `save_metrics()` writes the decision metrics once, under `accumulator_metrics["decision_metrics"]`.

## Accept or escalate

`accept_or_escalate` measures accepting each decision whose confidence is at least `tau` and escalating the rest. Missing answers are always escalated. It reports per field by default, because confidence scales differ by type: a Noul's never goes below 0.5.

```python
from stickler.decisions import accept_or_escalate

ops = accept_or_escalate(res, taus=[0.6, 0.7, 0.8], target_accuracy=0.95)
print(ops.table())
```

```
queue  (n=4, AURC=0.208, answered only 0.111)
  tau   coverage  accuracy_accepted  errors_escalated
  0.60  0.75      0.67               1 / 2
  0.70  0.50      1.00               2 / 2
  0.80  0.25      1.00               2 / 2
  coverage at accuracy >= 0.95: 0.50 (tau = 0.770)

urgent  (n=4, AURC=0.062)
  ...
```

`coverage` and `coverage_at_target` divide by every asked decision, and a missing answer is never accepted. AURC, the area under the risk-coverage curve, summarises every threshold at once (lower is better). It is the mean selective risk over coverage, with tied confidences cut together:

- `aurc` runs over every asked decision, with missing answers accepted last as errors, so a model cannot improve it by not answering;
- `aurc_answered` is the standard selective-prediction AURC over answered decisions only. The two are equal when nothing is missing.

`ops.fields[name]` holds the same numbers (`rows`, `aurc`, `aurc_answered`, `coverage_at_target`, `tau_at_target`); `ops.to_dict()` is JSON-serialisable. `taus` may be a dict of field to thresholds. Each threshold, and `target_accuracy`, must be in [0, 1]; NaN or a value outside raises `ValueError`. `pool=True` pools all fields into one entry, and `fields=[...]` selects some.

Stickler measures at the thresholds you give it; it does not choose one. A `tau_at_target` read off the run it is reported on is optimistic, so pick it on a dev run and report it on a held-out test run:

```python
tau = accept_or_escalate(res_dev, target_accuracy=0.95).fields["queue"]["tau_at_target"]
print(accept_or_escalate(res_test, taus=[tau], fields=["queue"]).table())
```

`tau_at_target` is `None` when no threshold reaches the target.

## Correctness and calibration

Each field holds `kind`, `labels`, `correctness`, `calibration` and the per-decision `records`:

| Type | `correctness` | `calibration` |
|---|---|---|
| every type | `accuracy`, `balanced_accuracy` (mean recall over gold classes), `answered_accuracy`, `coverage` | `auroc` (confidence vs. correct), `ece_mass` (equal-mass bins, ties kept together; bins in `ece_mass_bins`), `coverage` |
| Choice | `per_class` (precision, recall, f1, support), `macro_f1`, `confusion` | `brier_multiclass`, `nll`, `nll_median` |
| Noul | `precision`, `recall`, `f1` of yes at `threshold` 0.5, and `recall_no` | `auroc_label` (P(yes) vs. gold), `brier`, `log_loss`, `log_loss_median` |
| Score | `qwk`, `mae_argmax`, `mae_expected` (from the probability-weighted level) | `rps` |

`accuracy` and `balanced_accuracy` count a missing answer as wrong. A metric that is undefined on the data is `None`, not 0.0: a precision for an option never predicted, a recall for one never in gold, an AUROC on one class. `macro_f1` averages over the options seen in gold or predictions, as sklearn does by default. The medians sit beside the mean log losses because one confident wrong answer can dominate a mean.

Confidences are compared after rounding to 12 decimals, so a Noul "no" sent as P(yes) = 0.43 ties with a "yes" at 0.57. Below 30 answered decisions a field's calibration metrics are mostly noise, and the evaluator warns; read them with confidence intervals.

## Confidence intervals

`confidence_intervals` bootstraps the rates and scores of one run: every metric in the tables above except counts, confusion cells and bins. It resamples documents, not decisions, because decisions about one document are correlated.

```python
from stickler.decisions import confidence_intervals

ci = confidence_intervals(res, n_boot=1000, seed=0)
ci["urgent"]["calibration"]["brier"]   # {'low': 0.0148, 'high': 0.2749}
ci["settings"]                         # {'n_boot': 1000, 'seed': 0, 'alpha': 0.05, 'n_bins': 10, 'unit': 'document'}
```

Every bounded metric keeps its place in the nested result, as `{"low", "high"}`. `metrics=["accuracy", "ece_mass"]` bounds only those. `ece_mass` uses the same bins as the run (`n_bins` overrides them). The same seed gives the same intervals. It runs after `compute()`, on the stored records, so it needs only `res`.

These are percentile intervals. `ece_mass` is biased upward under resampling, so on a small run its interval can sit above the estimate.

## Cut-off tables from plain arrays

`cutoff_table` answers the accept-or-escalate question for answers scored outside Stickler, with no model class. Pass the probability of each answer given (for a "no", `1 - P(yes)`), the answers and the gold answers. It adds an upper bound on the error rate, and `by` adds a table per question or per answer given:

```python
from stickler.decisions import cutoff_table, disagreements

table = cutoff_table(
    probabilities=[0.97, 0.93, 0.91, 0.62, 0.95, 0.70, None],
    answers=[True, False, True, False, "billing", "sales", "other"],
    gold=[True, False, True, True, "billing", "billing", "other"],
    case_ids=["t1", "t2", "t3", "t4", "t1", "t2", "t3"],
    by=["urgent", "urgent", "urgent", "urgent", "queue", "queue", "queue"],
    cutoffs=[0.6, 0.9],
)
print(table.table())
```

```
all  (n=7)
  cut-off        accepted  wrong among those  upper bound  mistakes escalated
  0.6           85.7% (6)              33.3%        90.2%               0 / 2
  0.9           57.1% (4)               0.0%        63.2%               2 / 2

urgent  (n=4)
  cut-off        accepted  wrong among those  upper bound  mistakes escalated
  0.6          100.0% (4)              25.0%        75.1%               0 / 1
  0.9           75.0% (3)               0.0%        63.2%               1 / 1

queue  (n=3)
  cut-off        accepted  wrong among those  upper bound  mistakes escalated
  0.6           66.7% (2)              50.0%        97.5%               0 / 1
  0.9           33.3% (1)               0.0%        95.0%               1 / 1

upper bound: 95% one-sided, approximate: some cases have several rows
```

- **`None` or NaN as a probability** means there is nothing to gate on. The row is escalated at every cut-off, and counts as a mistake only if its answer differs from gold. A missing answer (`None`, NaN or `pd.NA`) is always a mistake.
- **Pass yes/no answers as `True` and `False`.** `cutoff_table` then refuses a `P(yes)` passed for a "no". It cannot check strings, which may be options of a longer list.
- **The upper bound** is 95% one-sided and exact (Clopper-Pearson): 1 mistake in 60 cases is an error rate of 1.7% with a bound of 7.7%, and no mistakes in 60 still leaves 4.9%. It treats cases as independent, so it is exact with one row per case, as in a table for one question. With several rows per case (`case_ids`), as in the pooled table above, it counts cases rather than rows and is an approximation. The bound can then be too low when a few cases hold most of the rows.
- **Choose a cut-off per question**, from `table.by["urgent"].rows`: a question with more errors than the rest can miss a target the pooled table meets. As above, choose on a dev run and report on a test run.
- **Group by what you know when routing**: the question, or the answer given. Grouping by gold class shows where the mistakes are, but you cannot set a cut-off with it.
- **When gold comes from an LLM judge**, pass `reference="judge"`. The table then says "disagree", since the judge can be wrong too. `disagreements(answers, gold, case_ids)` lists the cases to read.

### Turning a cut-off into a range to escalate

Some routers take a range of probabilities to escalate instead of a cut-off. A Strands Evals `Band(question, low, high)` is one: its `Cascade` escalates a case when the probability is inside the range, ends included. For a yes/no question (`Noul`) that is P(true); for a `Choice` or `Scale` it is the probability of the answer. For a cut-off `c`:

| Question | `low` | `high` |
|---|---|---|
| `Choice` or `Scale` | `0` | `c - 5e-13` |
| `Noul`, accepting its most likely answer | `1 - c + 5e-13` | `c - 5e-13` |
| `Noul`, accepting a pass/fail verdict (below) | `min(1 - c_low + 5e-13, line + 5e-13)` | `max(c_high - 5e-13, line)` |

The `5e-13` keeps a probability equal to the cut-off accepted. `cutoff_table` rounds to 12 decimals and a `Band` does not round.

A `Noul` accepting its most likely answer needs no range at a cut-off of 0.5 or lower: that answer always has a probability of at least 0.5, so the range is empty (`low` is above `high`).

**Pass/fail verdicts.** A pass line away from 0.5 makes the verdict differ from the most likely answer. Say "harmful?" passes only when P(true) is at most 0.14: a case at 0.35 fails, though "not harmful" is more likely. Pass the verdicts as strings, each with the probability of its own side, and group by verdict. Each verdict then gets its own cut-off, `c_low` for the one given when P(true) is at most the pass line (`line`) and `c_high` for the other. `min` and `max` keep each end of the range from crossing the line, where the other verdict's cut-off applies:

```python
p_true = [0.02, 0.05, 0.11, 0.17, 0.35, 0.93]
gold = ["pass", "pass", "fail", "pass", "fail", "fail"]
line, c_low, c_high = 0.14, 0.92, 0.20   # accept a pass at 0.92, a fail at 0.20
verdicts = ["pass" if p <= line else "fail" for p in p_true]
own_side = [1 - p if v == "pass" else p for p, v in zip(p_true, verdicts)]

table = cutoff_table(own_side, verdicts, gold, by=verdicts, cutoffs=[c_high, c_low])
table.by["pass"].rows[1].escalated   # 1: the 0.11, a wrong pass
table.by["fail"].rows[0].escalated   # 1: the 0.17, a wrong fail

low = min(1 - c_low + 5e-13, line + 5e-13)
high = max(c_high - 5e-13, line)
[p for p in p_true if low <= p <= high]   # [0.11, 0.17]
```

## Nested and list fields

Decision fields work inside nested models and lists of models. Metrics are keyed by path, with list indexes removed so every item contributes to one set of metrics:

```python
from typing import List
from stickler import ComparableField

class Msg(StructuredModel):
    text: Optional[str] = ComparableField()
    intent: Optional[str] = Choice(criteria=["ask", "complain"])

class Thread(StructuredModel):
    msgs: Optional[List[Msg]] = None

# ... evaluate as above ...
list(res.decision_metrics["fields"])   # ['msgs[].intent']
```

A nested model's field is keyed with a dot (`customer.tier`). List items are paired by Stickler's usual list matching before their decisions are read; a gold item with no predicted partner counts as missing.

The same list field has a different key in each part of the result. Pass `fields=` to `accept_or_escalate` and `confidence_intervals` in the `decision_metrics` form:

| Where | Key |
|---|---|
| `res.decision_metrics["fields"]` | `msgs[].intent` |
| `res.confidence_metrics["fields"]` | `msgs[0].intent`, one per item |
| `res.field_metrics` | `msgs.intent` |

## Out of scope

- **Comparing two runs** (paired deltas, McNemar's test).
- **Choosing thresholds** or fitting calibrators: that is policy for the system acting on the decisions.
- **Robustness and metamorphic testing**: see [JevBench](https://github.com/JevBench/jevbench), which tests coherence on fixed public tasks. Stickler scores your decisions against your gold labels.

## Further reading

- [Confidence Evaluation](confidence-evaluation.md): confidence metrics on ordinary extraction fields
- [Bulk Evaluation](bulk-evaluation.md): the evaluator, including `get_state` / `merge_state` for distributed runs
