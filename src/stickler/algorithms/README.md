# `stickler.algorithms`: optimal assignment between two lists

One public class. `HungarianMatcher` pairs the items of two lists so
that the total similarity is as high as it can be, which is what lets a list
field be scored without caring about order. Its internal callers are on
the traditional evaluation path.

**ANLS Star does not go through this class.** `trees/list_tree.py` calls
the solver itself in `ANLSList._hungarian` and turns the assignment into averaged
NLS scores rather than into the counts below, so nothing here reaches it. That
is another face of [#135](https://github.com/awslabs/stickler/issues/135), the
two parallel evaluation paths.

**Both paths share one solver**, `solve_assignment()` in `assignment.py`: pure
Python, no state between calls, so it is safe in threads and picks the same
pairing on every install. The tests check it against SciPy. It returns the
lowest total cost and knows nothing about thresholds. `_ranking_matrix()` in
`hungarian.py` breaks ties before the solve, by a bonus too small to outrank a
real difference in similarity. `ANLSList` favors exact matches the same way and
breaks no other tie, so there element order can still decide.

```python
from stickler.algorithms import HungarianMatcher
from stickler.comparators import LevenshteinComparator

matcher = HungarianMatcher(LevenshteinComparator(), match_threshold=0.7)
matcher.calculate_metrics(["apple", "banana"], ["banana", "aple"])
```

## The two methods, and which one to call

| Method | Returns | Use it when |
|---|---|---|
| `match(list1, list2)` | `(matched_indices, similarity_matrix)` | you want the assignment and the raw scores, and you will classify them yourself |
| `calculate_metrics(list1, list2)` | nine keys, described below | you want the assignment already classified against `match_threshold` |

A pair that `is_pair_excluded` excludes is not scored: the comparator is not
called for it, and `similarity_matrix` holds `0.0` there.

`__call__` and `binary_compare` are legacy wrappers that return only
`(tp, fp)`.

## What the counts mean

The assignment decides what is paired. `match_threshold` then splits the paired
items into two groups. It never puts a pair back into the unpaired counts. With
`m` and `n` as the two list lengths and `k` as the pair count, which is
`min(m, n)` unless `is_pair_excluded` vetoes pairs:

| Key | Meaning | Closed form |
|---|---|---|
| `tp` | pair scoring at or above the threshold | |
| `fd` | pair scoring below the threshold, a false discovery | `k` minus `tp` |
| `fn` | ground truth item with no partner | `m` minus `k` |
| `fa` | prediction item with no partner, a false alarm | `n` minus `k` |
| `fp` | the rollup, `fd` plus `fa` | `n` minus `tp` |

The four leaf counts cover `m + n - k` items once each, so nothing is counted
twice and nothing is dropped. Without exclusions `k` is `min(m, n)` and only one
of `fn` and `fa` can be non zero. With exclusions both can be: a 1 x 1 input
whose pair is vetoed gives `fn` 1 and `fa` 1.
`tp + fp == n` and `tp + fn + fd == m`, which is why `precision` and `recall`
have a denominator in closed form and the method needs no special case per
input shape.

`recall` is `tp / m`, so its denominator includes `fd`. That is the
`recall_with_fd=True` convention, and it is the one place the returned dict
cannot be read as a whole: applying the project's default `TP / (TP + FN)` to
the `fn` beside it gives a different, higher number. The `Returns` block of
`calculate_metrics` says so too, since that is where a direct caller looks.

A paired item is never also reported as missing. That was the defect in
[#231](https://github.com/awslabs/stickler/issues/231), where `fn` was derived
as `m` minus `tp` and so counted every low score pair as a missing item while
the method was returning that same pair inside `matched_pairs`. The fix reaches
only this class, so it says nothing about how `anls_score` treats a low score
pair; that runs through `trees/list_tree.py`.

## Before reading `tp`

**`match_threshold=0.0` is a capture all sentinel, not a threshold.** Every
score satisfies zero, so `tp` counts pairs rather than true positives.
`ComparisonHelper.compare_unordered_lists` builds a matcher this way on
purpose and reads only `matched_pairs`. Nothing should read `tp` from a
matcher built with `0.0`.

**The threshold test is `ThresholdHelper.is_above_threshold`**, the one every
classification threshold uses (see
[Meeting a Threshold](https://awslabs.github.io/stickler/Getting-Started/thresholds-and-metrics/#meeting-a-threshold)).
It accepts a score up to `1e-10` under the threshold, so a float rounding
error does not turn a TP into an FD
([#417](https://github.com/awslabs/stickler/issues/417)).

## How the evaluator uses it

All internal callers read **only** `matched_pairs` and classify the scores
themselves:

| Caller | What it does with the pairs |
|---|---|
| `HungarianHelper.get_complete_matching_info` | derives the matched and unmatched index sets for object matching over `List[StructuredModel]` |
| `ComparisonHelper.compare_unordered_lists` | hands them to `unordered_list_metrics`, which counts against its own `classification_threshold` |
| `ComparisonHelperBase.get_optimal_assignments` | provides pairings for direct report-helper calls; `compare_with` reports instead reuse the scoring pass's pairings |

`unordered_list_metrics` uses the same derivation and the same threshold test as
`calculate_metrics`, so for the same pairs and threshold the two return the same
counts.

Because these callers do not read the counts, a change to how `calculate_metrics`
classifies cannot move an evaluator score. It is a public API in its own right
though, so a change there is still breaking for a direct caller.

## Warnings about a pair

`match()` and `calculate_metrics()` hold back what the comparator warns about
each pair through `warn_if_kept()` and emit it only for the pairs they keep.
Every caller gets this, whether or not it scores the kept pairs again.

## Design notes

**One derivation, one return.** The method used to return from five places, one
per input shape, three of which carried their own hardcoded rate values. Those
copies are what let the single item shortcut drift away from the general path in
[#224](https://github.com/awslabs/stickler/issues/224). The shortcut now
produces the pair and stops, and the counting below it is shared.

**Why the shortcut exists.** One item on each side has only one possible
assignment, so calling the solver is pure overhead on the most common list
shape. It is a performance branch, not a semantic one, and
`test_hungarian_path_parity.py` exists to keep it that way.

**`normalize_values` defaults to `True` and should usually be `False`.** It
lowercases and `str()` coerces every item before the comparator sees it, which
overrides the comparator a field declared and makes `List[bbox]` unscoreable.
See the note in `HungarianMatcher.__init__` for which call sites opt out and
why the default cannot change yet.

## Tests

`tests/common/algorithms/`. See the README there for what each file pins.
