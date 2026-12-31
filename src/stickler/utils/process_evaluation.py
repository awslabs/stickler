from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, PrivateAttr, model_validator

from stickler.results import (
    Counts,
    DocumentSummary,
    FieldMetrics,
    _ByPath,
    _Rates,
    build_field_metrics,
    counts_from_metrics,
    merge_paths,
    render_bulk,
)
from stickler.utils.markdown_util import MarkdownUtil


class ProcessEvaluation(_ByPath, _Rates, BaseModel):
    """The totals of a bulk run.

    ``print(result)`` shows the totals, the lowest-scoring documents (with
    ``keep_documents=True``) and every field.
    ``result["billing.city"]`` is short for ``result.fields["billing.city"]``.
    ``precision``, ``recall``, ``f1`` and ``accuracy`` read ``overall``.

    ``overall``, ``fields`` and ``weighted_overall_score`` hold the same numbers as the
    ``metrics`` and ``field_metrics`` dicts.
    """

    model_config = ConfigDict(use_attribute_docstrings=True)

    schema_version: Literal[1] = 1
    """Version of this shape. Changes only when a field is removed or changes
    meaning."""
    stickler_version: Optional[str] = None
    """The stickler release that scored every document. ``None`` when that is not known:
    documents scored by different releases, any added from a saved ``compare_with()``
    result, or a result saved without a release. Loading keeps the saved value."""
    document_count: Optional[int] = None
    """Documents counted. Leaves out documents that raised (see ``errors``) and
    repeats an accumulator rejected."""
    weighted_overall_score: float = 0.0
    """Mean of the documents' ``overall_score``, so it respects field weights. 0.0 when
    no document has a score."""
    overall: Counts = Counts()
    """Counts over the top-level fields of every document, plus one ``fn`` for each
    document that raised unless ``elide_errors`` is set."""
    aggregate: Optional[Counts] = None
    """Counts over every value in every document, including those inside lists and
    nested objects. A document that raised adds one ``fn``, as in ``overall``.
    ``None`` when not known: a loaded state or a saved comparison came without it."""
    fields: Dict[str, FieldMetrics] = {}
    """Dotted path to that field's totals. With a ``target_schema``, holds every path it
    declares, even when no document had data there."""
    documents: Optional[List[DocumentSummary]] = None
    """One summary per counted document, in the order they were added. ``None`` unless
    the evaluator was created with ``keep_documents=True``."""
    metrics: Optional[Dict[str, Any]] = None
    """``overall`` as a dict, with ``cm_precision``, ``cm_recall``, ``cm_f1``,
    ``cm_accuracy`` and ``weighted_overall_score``."""
    field_metrics: Optional[Dict[str, Any]] = None
    """``fields`` as dicts, for the paths found in the data. ``mean_score`` is left out
    where no document scored the field."""
    errors: Optional[List[Dict[str, Any]]] = None
    """One record for each document or accumulator that raised, with ``doc_id``,
    ``error`` and ``error_type``."""
    matrix: Optional[Any] = None
    """A pandas DataFrame shown by ``to_md()``. Not set by the evaluator."""
    total_time: Optional[float] = None
    """Seconds since the evaluator was created or reset."""
    non_matches: Optional[List[Dict[str, Any]]] = None
    """The failure records of every document, each with its ``doc_id``. ``None`` when
    ``document_non_matches`` is off, or after ``load_state()`` or ``merge_state()``
    brought in documents, whose rows the state does not carry."""
    confidence_metrics: Optional[Dict[str, Any]] = None
    """``accumulator_metrics["confidence_metrics"]``."""
    decision_metrics: Optional[Dict[str, Any]] = None
    """Choice, Score and Noul metrics by field, when the schema declares decision
    fields. Same as ``accumulator_metrics["decision_metrics"]``."""
    accumulator_metrics: Optional[Dict[str, Any]] = None
    """Each accumulator's metrics, by accumulator name."""
    accumulator_errors: Optional[Dict[str, int]] = None
    """How many documents each accumulator failed on. ``None`` when none failed. Those
    documents still count everywhere else."""

    # True when `non_matches` is empty because a comparison result carried no
    # records, so the reports do not read `[]` as "every field matched" (#425).
    _non_matches_uncollected: bool = PrivateAttr(False)

    @model_validator(mode="after")
    def _type_the_dicts(self) -> "ProcessEvaluation":
        """Fill the typed fields of a result built from the dicts alone."""
        given = self.model_fields_set
        metrics = self.metrics or {}
        if "overall" not in given:
            self.overall = counts_from_metrics(metrics)
        if "weighted_overall_score" not in given:
            score = metrics.get("weighted_overall_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                self.weighted_overall_score = float(score)
        if "fields" not in given and self.field_metrics:
            self.fields = build_field_metrics(self.field_metrics, self.field_metrics)
        return self

    def model_copy(
        self,
        *,
        update: Optional[Dict[str, Any]] = None,
        deep: bool = False,
    ) -> "ProcessEvaluation":
        copy = super().model_copy(update=update, deep=deep)
        if not update:
            return copy
        if "metrics" in update:
            metrics = copy.metrics or {}
            if "overall" not in update:
                copy.overall = counts_from_metrics(metrics)
            if "aggregate" not in update:
                copy.aggregate = None  # the dicts do not hold it
            if "weighted_overall_score" not in update:
                score = metrics.get("weighted_overall_score")
                copy.weighted_overall_score = (
                    float(score)
                    if isinstance(score, (int, float)) and not isinstance(score, bool)
                    else 0.0
                )
        if "field_metrics" in update and "fields" not in update:
            entries = copy.field_metrics or {}
            copy.fields = build_field_metrics(merge_paths(self.fields, entries), entries)
        return copy

    if TYPE_CHECKING:

        def __getitem__(self, path: str) -> FieldMetrics: ...

    def _rate_counts(self) -> Counts:
        return self.overall

    def __str__(self) -> str:
        return render_bulk(self)

    def to_md(self) -> str:
        """
        Converts the evaluation results to a markdown representation using MarkdownUtil.

        Returns:
            A string containing the markdown representation of the evaluation results.
        """

        sections = []

        # Add overall metrics section if available
        if self.metrics:
            sections.append("## Overall Metrics")
            sections.append(MarkdownUtil.table_dict(self.metrics))
            sections.append("")

        # Add field metrics section if available
        if self.field_metrics:
            sections.append("## Field Metrics")
            sections.append(MarkdownUtil.table_dict(self.field_metrics))
            sections.append("")

        # Add errors section if available
        if self.errors and len(self.errors) > 0:
            sections.append("## Errors")
            sections.append(MarkdownUtil.table_list(self.errors))
            sections.append("")

        # Add total time section if available
        if self.total_time is not None:
            sections.append("## Processing Time")
            sections.append(f"Total processing time: {self.total_time:.2f} seconds")
            sections.append("")

        # Add structured confidence metrics if available
        if self.confidence_metrics:
            overall = self.confidence_metrics.get("overall", {})
            if overall:
                sections.append("## Confidence Metrics (Overall)")
                for metric_name, metric_result in overall.items():
                    val = metric_result.get("value")
                    if val is not None:
                        sections.append(f"- {metric_name}: {val:.4f}")
                    else:
                        sections.append(f"- {metric_name}: N/A")
                sections.append("")

            fields = self.confidence_metrics.get("fields", {})
            if fields:
                sections.append("## Confidence Metrics (Per-Field)")
                for field_path, field_metrics in fields.items():
                    parts = []
                    for metric_name, metric_result in field_metrics.items():
                        val = metric_result.get("value")
                        parts.append(f"{metric_name}={val:.4f}" if val is not None else f"{metric_name}=N/A")
                    sections.append(f"- {field_path}: {', '.join(parts)}")
                sections.append("")

        # Add matrix section if available
        # Note: Matrix handling depends on its structure, this is a simple example
        if self.matrix is not None and not self.matrix.empty:
            sections.append("## Confusion Matrix")
            sections.append(MarkdownUtil.table_df(df=self.matrix))

        return "\n".join(sections).strip()
