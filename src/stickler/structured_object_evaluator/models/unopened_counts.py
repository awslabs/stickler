"""Counts for values that were never compared field by field.

``aggregate`` counts every value in a document once. The fields of a matched
list item count themselves. A missing, extra or rejected item has no fields in
the result tree, so its values are counted here and carried on the node as
``unopened`` until ``AggregateMetricsCalculator`` adds them and drops the key.
"""

from typing import Any, Dict, Iterable, Optional, Tuple

from .comparison_helper import list_pair_is_one_value
from .null_helper import NullHelper
from .structured_model import StructuredModel, _is_decision_field_info

COUNTS = ("tp", "fa", "fd", "fp", "tn", "fn")


def holds_models(value: Any) -> bool:
    """Whether ``value`` is a ``StructuredModel`` or a list with one in it."""
    if isinstance(value, list):
        return any(isinstance(item, StructuredModel) for item in value)
    return isinstance(value, StructuredModel)


def count_values(value: Any, gt: Optional[Any] = None) -> int:
    """How many single values ``value`` holds.

    A list has one per present element, and a dict, a plain model or a list its
    comparator reads whole is one. ``gt`` is what a prediction was paired with:
    a decision it answers that ``gt`` did not ask is not counted.
    """
    if isinstance(value, list):
        return sum(
            count_values(item) if isinstance(item, StructuredModel) else 1
            for item in NullHelper.present(value)
        )
    if not isinstance(value, StructuredModel):
        return int(not NullHelper.is_effectively_null_for_primitives(value))

    total = 0
    for name, field in type(value).model_fields.items():
        if name == "extra_fields":
            continue
        item = getattr(value, name)
        gt_item = getattr(gt, name, None)
        if gt is not None and gt_item is None and _is_decision_field_info(field):
            continue
        if isinstance(item, list) and list_pair_is_one_value(
            type(value),
            name,
            value._get_comparison_info(name).comparator,
            item,
            item,
        ):
            total += int(not NullHelper.is_effectively_null_for_lists(item))
        else:
            total += count_values(item, gt_item)
    return total


def unopened_counts(pairs: Iterable[Tuple[Any, Any]]) -> Dict[str, int]:
    """Counts for (expected, predicted) pairs whose fields were not compared.

    None of their values is right. Each is an FD while both sides have one
    left, then an FN or an FA. Pass ``None`` for a side that is missing.
    """
    counts = dict.fromkeys(COUNTS, 0)
    for gt, pred in pairs:
        expected, predicted = count_values(gt), count_values(pred, gt)
        both = min(expected, predicted)
        counts["fd"] += both
        counts["fn"] += expected - both
        counts["fa"] += predicted - both
    counts["fp"] = counts["fd"] + counts["fa"]
    return counts


def add_unopened(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    """Add to ``target`` the counts of ``source`` that no field below it holds."""
    counts = source.get("unopened")
    if counts is None:
        counts = {} if source.get("fields") else source.get("overall", {})
    total = target.setdefault("unopened", dict.fromkeys(COUNTS, 0))
    for metric in COUNTS:
        total[metric] += int(counts.get(metric, 0))
