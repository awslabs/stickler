---
title: Evaluating tool calls
description: "Check whether an agent called the right tools with the right arguments."
---

# Evaluating tool calls

Did the agent call the right tools with the right arguments? Compare the recorded calls offline. No tool or model needs to run.

By default, Stickler pairs list items regardless of order. A call can still count as correct if its other fields score high enough to offset a wrong argument. And `matched` applies a threshold to the average score. With two three-field weather calls (`tool`, `city`, `unit`), changing Paris to Lyon in one call can give `matched=True` and F1 `0.667`.

## Require exact arguments

Use `required_match=True` on the tool name so different tools never pair. Serialize each argument dictionary with sorted keys so tools can have different arguments and key order doesn't matter. This compares JSON exactly, so even `1` and `1.0` differ.

Set the call's `match_threshold` to `1.0` so both fields must agree for a true positive. Keeping arguments out of the pairing requirement lets you distinguish a wrong argument from a missing call.

```python
import json

from stickler import ComparableField, ExactComparator, StructuredModel, evaluate


class Call(StructuredModel):
    match_threshold = 1.0

    tool: str = ComparableField(comparator=ExactComparator(), required_match=True)
    args: str = ComparableField(comparator=ExactComparator())


class Trace(StructuredModel):
    calls: list[Call] = ComparableField()


def trace(rows, ordered=False):
    calls = []
    for index, (tool, args) in enumerate(rows):
        key = f"{index}:{tool}" if ordered else tool
        calls.append(Call(tool=key, args=json.dumps(args, sort_keys=True)))
    return Trace(calls=calls)


weather = ("weather", {"city": "Paris", "unit": "C"})
timer = ("timer", {"seconds": 30})
wrong = ("weather", {"city": "Rome", "unit": "C"})
expected = [weather, timer]

print("case          tp fn fa fd matched F1")
for case, actual, ordered in [
    ("reversed", [timer, weather], False),
    ("ordered", [timer, weather], True),
    ("missing", [weather], False),
    ("extra", [weather, timer, timer], False),
    ("wrong city", [wrong, timer], False),
]:
    result = evaluate(trace(expected, ordered), trace(actual, ordered))
    counts = result["calls"].overall
    print(f"{case:13} {counts.tp:2} {counts.fn:2} {counts.fa:2} {counts.fd:2}"
          f" {str(result.matched):7} {result.f1:.3f}")
```

```text
case          tp fn fa fd matched F1
reversed       2  0  0  0 True    1.000
ordered        0  2  2  0 False   0.000
missing        1  1  0  0 False   0.667
extra          2  0  1  0 False   0.800
wrong city     1  0  0  1 True    0.667
```

## Read the call counts

Use `result["calls"].overall` to count whole calls. For a strict pass, require `counts.fn == counts.fa == counts.fd == 0`.

- **Reversed** gives two true positives (`tp`). To enforce order, the **ordered** row prefixes each tool name with its position in its own trace. Neither key matches after the swap, leaving two missing and two extra calls. An insertion also shifts every later position.
- **Missing** leaves one expected timer unpaired (`fn`). **Extra** leaves one predicted timer unpaired (`fa`).
- **Wrong city** pairs the weather calls by name, but the arguments disagree (`fd`). The timer scores 1 and the weather call scores 0.5. Their average of 0.75 clears the default 0.7 threshold for the trace, even though only one call is correct.

See [Hungarian matching](../../Advanced/hungarian-matching.md) for how Stickler pairs repeated calls.
