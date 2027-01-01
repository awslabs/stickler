"""Typed parts of an evaluation result, and the one metric formula behind them.

``EvalResult`` (``stickler.auto.facade``) and ``ProcessEvaluation``
(``stickler.utils.process_evaluation``) are built from these. The docstring under
each field is its documentation everywhere: the API reference, the JSON Schema
(``use_attribute_docstrings``) and editor tooltips.

Imports nothing from ``stickler``, so any module can use it without a cycle.
"""

from __future__ import annotations

import difflib
import re
from typing import (
    Any,
    Collection,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Union,
)

from pydantic import BaseModel, ConfigDict, computed_field, field_serializer
from pydantic_core import to_jsonable_python

_INDEX = re.compile(r"\[\d*\]")


def derived_metrics(
    tp: int, fp: int, fn: int, tn: int, fd: int = 0, recall_with_fd: bool = False
) -> Dict[str, float]:
    """Precision, recall, F1 and accuracy from counts, 0.0 where undefined.

    ``fp`` is ``fd + fa``. ``fd`` is read only when ``recall_with_fd`` adds it to
    the recall denominator.
    """
    missed = fn + fd if recall_with_fd else fn
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + missed) if tp + missed > 0 else 0.0
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "cm_precision": precision,
        "cm_recall": recall,
        "cm_f1": f1,
        "cm_accuracy": (tp + tn) / total if total > 0 else 0.0,
    }


class _Rates:
    """``precision``, ``recall``, ``f1`` and ``accuracy`` over ``_rate_counts()``.

    Plain properties: only ``Counts`` saves them (see there).
    """

    def _rate_counts(self) -> "Counts":
        raise NotImplementedError

    def _rate(self, key: str) -> float:
        c = self._rate_counts()
        return derived_metrics(tp=c.tp, fp=c.fp, fn=c.fn, tn=c.tn)[key]

    @property
    def precision(self) -> float:
        """``tp / (tp + fp)``. 0.0 when nothing was predicted."""
        return self._rate("cm_precision")

    @property
    def recall(self) -> float:
        """``tp / (tp + fn)``. 0.0 when nothing was expected.

        A wrong value (``fd``) does not lower recall, only a missing one does.
        """
        return self._rate("cm_recall")

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall. 0.0 when both are 0.0."""
        return self._rate("cm_f1")

    @property
    def accuracy(self) -> float:
        """``(tp + tn) / (tp + tn + fp + fn)``. 0.0 when there are no counts."""
        return self._rate("cm_accuracy")


class _ByPath:
    """``result[path]`` and ``path in result`` over ``fields``."""

    def __getitem__(self, path: str) -> Any:
        """``fields[path]``, suggesting the closest path when there is none."""
        try:
            return self.fields[path]
        except KeyError:
            close = difflib.get_close_matches(str(path), self.fields, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise KeyError(f"no field {path!r}.{hint}") from None

    def __contains__(self, path: object) -> bool:
        return path in self.fields


class Counts(_Rates, BaseModel):
    """Confusion counts, with precision, recall, F1 and accuracy as properties."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    tp: int = 0
    """True positives: a value was expected and the prediction met the threshold."""
    fd: int = 0
    """False discoveries: a value was expected and the prediction was wrong."""
    fa: int = 0
    """False alarms: nothing was expected and the prediction had a value."""
    fn: int = 0
    """False negatives: a value was expected and the prediction had none."""
    tn: int = 0
    """True negatives: nothing was expected and nothing was predicted."""

    @computed_field
    @property
    def fp(self) -> int:
        """False positives: ``fd + fa``."""
        return self.fd + self.fa

    def _rate_counts(self) -> "Counts":
        return self

    # Saved on Counts only: FieldResult, FieldMetrics, DocumentSummary and
    # ProcessEvaluation hold a saved Counts, so saving the rates on them would
    # repeat them. Loading ignores them. The docstrings repeat _Rates' because
    # mkdocstrings does not read them through computed_field.
    precision = computed_field(_Rates.precision)
    """``tp / (tp + fp)``. 0.0 when nothing was predicted."""
    recall = computed_field(_Rates.recall)
    """``tp / (tp + fn)``. 0.0 when nothing was expected.

    A wrong value (``fd``) does not lower recall, only a missing one does.
    """
    f1 = computed_field(_Rates.f1)
    """Harmonic mean of precision and recall. 0.0 when both are 0.0."""
    accuracy = computed_field(_Rates.accuracy)
    """``(tp + tn) / (tp + tn + fp + fn)``. 0.0 when there are no counts."""

    @classmethod
    def _of(cls, block: Any) -> "Counts":
        """From an ``overall`` or ``aggregate`` dict. Zeros when it is absent."""
        block = block if isinstance(block, dict) else {}
        return cls(**{key: block.get(key, 0) for key in cls.model_fields})


class FieldResult(_Rates, BaseModel):
    """One field's result in one document.

    ``precision``, ``recall``, ``f1`` and ``accuracy`` read ``overall``.
    """

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    path: str
    """Dotted path without list positions: ``line_items.description`` covers that
    field in every item."""
    kind: Optional[Literal["value", "object", "list"]] = None
    """What the model declares at this path. ``None`` when the path was found only in
    the data, such as inside a field typed ``Any``."""
    comparator: Optional[str] = None
    """Class name of the comparator. ``None`` when ``kind`` is ``None``."""
    threshold: Optional[float] = None
    """Similarity at or above which the field matches. ``None`` when ``kind`` is
    ``None``."""
    weight: Optional[float] = None
    """The field's share of its parent's score, relative to its siblings. ``None``
    when ``kind`` is ``None``."""
    raw_similarity_score: Optional[float] = None
    """Similarity from 0.0 to 1.0 before the threshold is applied. ``None`` in the
    same cases as ``threshold_applied_score``."""
    threshold_applied_score: Optional[float] = None
    """The score that counts toward ``overall_score``: the raw similarity, or 0.0 when
    it is below ``threshold`` and the field clips. ``None`` when the field has no
    score in this document: it is inside a list (read the counts instead), its parent
    was not compared, or it is a decision question that was not asked."""
    overall: Counts = Counts()
    """Counts at this level. A value counts once, an object counts once as a whole,
    and a list counts its items. Inside a list, counts cover matched items only.
    All zero when the field was not compared."""
    aggregate: Counts = Counts()
    """Counts of the values underneath this field. Same as ``overall`` for a value.
    On a list, includes the values of missing, extra and rejected items."""

    def _rate_counts(self) -> Counts:
        return self.overall


class FieldComparison(BaseModel):
    """One expected value next to the value it was compared with."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    schema_path: str
    """Key into ``EvalResult.fields``: ``expected_key`` without list positions."""
    expected_key: str
    """Where the value is in the ground truth, such as ``line_items[4]``. Positions
    are empty (``line_items[]``) for an extra predicted item."""
    expected_value: Any = None
    """The ground truth value. ``None`` when there is none."""
    actual_key: Optional[str] = None
    """Where the value is in the prediction. List items are paired by similarity, so
    the position can differ from ``expected_key``. ``None`` when nothing was
    paired."""
    actual_value: Any = None
    """The predicted value. ``None`` when there is none."""
    match: bool
    """Whether the pair matched. Two absent values match."""
    score: Optional[float] = None
    """Similarity from 0.0 to 1.0 before the threshold is applied."""
    weighted_score: Optional[float] = None
    """The score after the threshold, times the field's weight. A list item's row
    leaves out the list's weight."""
    reason: str = ""
    """Why it matched or not, such as ``below threshold (0.733 < 0.8)``."""

    @field_serializer("expected_value", "actual_value", when_used="json")
    def _value_as_json(self, value: Any) -> Any:
        return to_jsonable_python(value, fallback=repr)


class FieldMetrics(_Rates, BaseModel):
    """One field's totals over every document in a bulk run.

    ``precision``, ``recall``, ``f1`` and ``accuracy`` read ``overall``.
    """

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    path: str
    """Dotted path without list positions: ``line_items.description`` covers that
    field in every item of every document."""
    overall: Counts = Counts()
    """Counts summed over the documents, by the rules of ``FieldResult.overall``.
    All zero when no document had the field."""
    mean_score: Optional[float] = None
    """Mean of the field's score over the documents that scored it. ``None`` when none
    did, and for a value inside a list. For an object or list inside a list, each
    document contributes the mean over its matched items."""

    def _rate_counts(self) -> Counts:
        return self.overall


class DocumentSummary(_Rates, BaseModel):
    """One document's line in a bulk run.

    ``precision``, ``recall``, ``f1`` and ``accuracy`` read ``overall``.
    """

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    doc_id: Union[str, int]
    """The id passed to ``update()``, or ``doc_<n>`` when there was none."""
    overall_score: Optional[float] = None
    """The document's ``overall_score``. ``None`` when it has no finite score."""
    matched: Optional[bool] = None
    """Whether ``overall_score`` meets the schema's ``match_threshold``. ``None``
    without a score or a ``target_schema``."""
    overall: Counts = Counts()
    """The document's counts, as in ``EvalResult.overall``."""

    def _rate_counts(self) -> Counts:
        return self.overall


def counts_from_metrics(metrics: Optional[Mapping[str, Any]]) -> Counts:
    """``Counts`` from a bulk ``metrics`` or ``field_metrics`` entry.

    An entry with ``fp`` but no ``fd``/``fa`` split, which only hand-written ones
    have, counts the unexplained ``fp`` as ``fd`` so the rates still agree.
    """
    metrics = metrics or {}
    counts = {
        key: int(metrics[key])
        for key in ("tp", "fp", "fd", "fa", "fn", "tn")
        if isinstance(metrics.get(key), (int, float))
    }
    unsplit = counts.pop("fp", 0) - counts.get("fd", 0) - counts.get("fa", 0)
    if unsplit > 0:
        counts["fd"] = counts.get("fd", 0) + unsplit
    return Counts(**counts)


def build_field_metrics(
    paths: Iterable[str], field_metrics: Mapping[str, Mapping[str, Any]]
) -> Dict[str, FieldMetrics]:
    """Type each ``field_metrics`` entry. A path without one gets zero counts."""
    out = {}
    for path in paths:
        entry = field_metrics.get(path)
        entry = entry if isinstance(entry, Mapping) else {}
        out[path] = FieldMetrics(
            path=path,
            overall=counts_from_metrics(entry),
            mean_score=entry.get("mean_score"),
        )
    return out


def build_field_comparisons(rows: List[Mapping[str, Any]]) -> List[FieldComparison]:
    """Type ``compare_with()``'s ``field_comparisons`` rows."""
    return [
        FieldComparison(
            **{**row, "match": bool(row["match"])},
            schema_path=_INDEX.sub("", row["expected_key"]),
        )
        for row in rows
    ]


def _ancestors(path: str) -> List[str]:
    parts = path.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def merge_paths(schema: Collection[str], data: Iterable[str]) -> List[str]:
    """Schema paths in order, with each path found only in the data after its parent."""
    paths = list(dict.fromkeys([*schema, *data]))
    if len(paths) > len(schema):
        position = {path: i for i, path in enumerate(paths)}
        paths.sort(key=lambda p: [position.get(a, -1) for a in [*_ancestors(p), p]])
    return paths


def build_fields(
    schema: Mapping[str, Mapping[str, Any]],
    raw: Mapping[str, Any],
    comparisons: List[FieldComparison],
    decisions: Collection[str] = (),
) -> Dict[str, FieldResult]:
    """Every declared path, plus any path found only in the data.

    Args:
        schema: Path to its ``kind``, ``comparator``, ``threshold`` and ``weight``.
        raw: A ``compare_with(include_confusion_matrix=True)`` dict.
        comparisons: The typed rows. Each row's ``schema_path`` gets an entry.
        decisions: Paths of decision questions, which score only when asked.
    """
    nodes: Dict[str, Mapping[str, Any]] = {}

    def walk(node: Mapping[str, Any], prefix: str) -> None:
        for name, child in (node.get("fields") or {}).items():
            nodes[prefix + name] = child
            walk(child, f"{prefix}{name}.")

    walk(raw.get("confusion_matrix") or {}, "")

    fields = {}
    for path in merge_paths(schema, [*nodes, *(c.schema_path for c in comparisons)]):
        node = nodes.get(path, {})
        overall = Counts._of(node.get("overall"))
        in_list = any(schema.get(a, {}).get("kind") == "list" for a in _ancestors(path))
        # The engine scores an unasked decision but counts nothing for it. Inside a
        # list it scores objects and lists but not values, so neither is shown.
        unasked = path in decisions and overall == Counts()
        scored = not in_list and not unasked
        fields[path] = FieldResult(
            path=path,
            **schema.get(path, {}),
            raw_similarity_score=node.get("raw_similarity_score") if scored else None,
            threshold_applied_score=(
                node.get("threshold_applied_score") if scored else None
            ),
            overall=overall,
            aggregate=Counts._of(node.get("aggregate")),
        )
    return fields


def _partly_wrong(result: Any) -> List[str]:
    """Objects and lists inside list items that match but hold wrong values.

    They have one matched row each, so ``failures`` does not show the wrong value.
    """
    paths = dict.fromkeys(
        row.schema_path for row in result.field_comparisons if row.match
    )
    nested = (result.fields[p] for p in paths if "." in p)
    return [
        f.path
        for f in nested
        if f.kind != "value"
        and f.threshold_applied_score is None
        and (f.aggregate.fp or f.aggregate.fn)
    ]


def _rate_text(value: float, c: Any) -> str:
    """A precision, recall or F1, or "-" when ``c`` leaves it nothing to measure.

    A field that is correctly empty counts only as a ``tn``, so its 0.0 is not a
    score (#915).
    """
    return f"{value:.3f}" if c.tp or c.fd or c.fa or c.fn else "-"


def _rates_line(rates: Any, c: Any, label: str = "") -> str:
    precision, recall, f1 = (
        _rate_text(v, c) for v in (rates.precision, rates.recall, rates.f1)
    )
    return (
        f"  {label}precision {precision}  recall {recall}  "
        f"f1 {f1}  (tp {c.tp}, fd {c.fd}, fa {c.fa}, fn {c.fn}, tn {c.tn})"
    )


def _field_table(fields: Mapping[str, Any], heading: str, score: str) -> List[str]:
    """One row per field, indented by depth. ``score`` names the attribute shown."""
    labels = {p: "  " * p.count(".") + p.rsplit(".", 1)[-1] for p in fields}
    width = max([len(label) for label in labels.values()] + [5])
    rows = [(labels[p], getattr(f, score), f.f1, f.overall) for p, f in fields.items()]
    # Wide enough for the largest count, and never narrower than for one document.
    n = max([len(str(v)) for *_, c in rows for v in (c.tp, c.fd, c.fa, c.fn, c.tn)] + [3])
    lines = [
        f"  {'field':{width}}  {heading:>5}     f1  "
        + " ".join(f"{key:>{n}}" for key in ("tp", "fd", "fa", "fn", "tn"))
    ]
    for label, value, f1, c in rows:
        shown = "-" if value is None else f"{value:.3f}"
        counts = " ".join(f"{v:>{n}}" for v in (c.tp, c.fd, c.fa, c.fn, c.tn))
        lines.append(f"  {label:{width}}  {shown:>5}  {_rate_text(f1, c):>5}  {counts}")
    return lines


def render_bulk(result: Any, max_documents: int = 5) -> str:
    """The text ``print(ProcessEvaluation)`` shows: totals, worst documents, fields."""
    count = result.document_count or 0
    title = f"ProcessEvaluation: {count} document{'' if count == 1 else 's'}"
    if result.errors:
        title += f", {len(result.errors)} errors (see result.errors)"
    lines = [
        title,
        f"  weighted_overall_score {result.weighted_overall_score:.3f}",
        _rates_line(result, result.overall),
    ]
    worst = sorted(
        (d for d in result.documents or () if d.overall_score is not None and d.overall_score < 1),
        key=lambda d: d.overall_score,
    )
    if worst:
        shown = worst[:max_documents]
        width = max(len(str(d.doc_id)) for d in shown)
        lines += ["", "  lowest scores:"]
        lines += [f"    {d.doc_id!s:{width}}  {d.overall_score:.3f}" for d in shown]
        if len(worst) > max_documents:
            lines.append(f"    ... {len(worst) - max_documents} more below 1.0")
    return "\n".join([*lines, "", *_field_table(result.fields, "mean", "mean_score")])


def render(result: Any, max_failures: int = 10) -> str:
    """The text ``print(EvalResult)`` shows: verdict, failures, then every field."""

    def short(value: Any) -> str:
        text = repr(to_jsonable_python(value, fallback=repr))
        return text if len(text) <= 60 else text[:57] + "..."

    title = "EvalResult" if result.doc_id is None else f"EvalResult {result.doc_id}"
    lines = [
        f"{title}: {'matched' if result.matched else 'not matched'}",
        f"  overall_score {result.overall_score:.3f} "
        f"(match_threshold {result.match_threshold:g})",
        _rates_line(result, result.overall),
    ]
    if result.aggregate != result.overall:
        # `overall` counts a list item once, so it can miss a wrong value in one.
        lines.append(_rates_line(result.aggregate, result.aggregate, "every value: "))
    lines.append("")
    failures = result.failures
    lines.append(f"  failures: {len(failures)}")
    for row in failures[:max_failures]:
        where = row.expected_key
        if row.actual_key not in (None, where):
            where += f" (predicted at {row.actual_key})"
        lines += [
            f"    {where}: {row.reason}",
            f"      expected {short(row.expected_value)}",
            f"      got      {short(row.actual_value)}",
        ]
    if len(failures) > max_failures:
        lines.append(f"    ... {len(failures) - max_failures} more in result.failures")
    partly_wrong = _partly_wrong(result)
    if partly_wrong:
        lines.append(
            f"  {', '.join(partly_wrong)}: matched, but holds wrong values. "
            "See result.non_matches"
        )

    return "\n".join(
        [*lines, "", *_field_table(result.fields, "score", "threshold_applied_score")]
    )
