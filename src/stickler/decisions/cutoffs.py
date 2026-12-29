"""Cut-off tables from plain arrays: what each confidence cut-off buys, with an error bound.

``accept_or_escalate`` measures a run Stickler evaluated. ``cutoff_table``
measures answers something else already scored: the caller passes one
probability, answer and gold answer per row, and no Stickler model is needed.
It adds an upper bound on the error rate and one table per group.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Optional, Sequence

import numpy as np

from .arrays import DecisionArrays
from .escalate import _check_unit_interval, accept_or_escalate, arrays_from_result
from .metrics import bootstrap_ci
from .normalize import sum_tolerance

DEFAULT_CUTOFFS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)

# (column heading, what a mistake is called). A judge can be wrong too, so a
# difference from it is a disagreement.
_WORDS = {
    "labels": ("wrong among those", "mistakes"),
    "judge": ("disagree among those", "disagreements"),
}


@dataclass(frozen=True)
class CutoffRow:
    """One cut-off.

    Attributes:
        cutoff: An answer is accepted when its probability is at least this.
        coverage: Share of all rows accepted; None when there are no rows.
        accepted: Number of rows accepted.
        escalated: Number of rows not accepted, including those with no probability.
        error_rate: Share of the accepted rows that differ from gold; None
            when nothing is accepted.
        error_upper: 95% one-sided upper bound on ``error_rate``; None when
            nothing is accepted.
        errors_escalated: Rows that differ from gold and were escalated.
        errors_total: Rows that differ from gold.
    """

    cutoff: float
    coverage: Optional[float]
    accepted: int
    escalated: int
    error_rate: Optional[float]
    error_upper: Optional[float]
    errors_escalated: int
    errors_total: int


@dataclass(frozen=True)
class CutoffTable:
    """A cut-off table over every row, and one per group in ``by``."""

    rows: List[CutoffRow]
    n: int
    reference: str = "labels"
    by: Dict[Hashable, "CutoffTable"] = field(default_factory=dict)

    def table(self) -> str:
        """A plain-text table: every row first, then one block per group."""
        among, mistakes = _WORDS[self.reference]
        sent = f"{mistakes} escalated"
        lines: List[str] = []
        for name, t in [("all", self), *self.by.items()]:
            lines.append(f"{name}  (n={t.n})")
            lines.append(f"  cut-off  {'accepted':>14}  {among}  upper bound  {sent}")
            for r in t.rows:
                accepted = f"{_pct(r.coverage)} ({r.accepted})"
                lines.append(
                    f"  {r.cutoff:<7.4g}  {accepted:>14}  {_pct(r.error_rate):>{len(among)}}  "
                    f"{_pct(r.error_upper):>11}  {f'{r.errors_escalated} / {r.errors_total}':>{len(sent)}}"
                )
            lines.append("")
        lines.append(
            f"upper bound: 95% one-sided, bootstrap over cases; 3 / cases accepted when there are no {mistakes}"
        )
        return "\n".join(lines)


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def cutoff_table(
    probabilities: Sequence[Optional[float]],
    answers: Sequence[Any],
    gold: Sequence[Any],
    *,
    case_ids: Optional[Sequence[Hashable]] = None,
    by: Optional[Sequence[Hashable]] = None,
    cutoffs: Sequence[float] = DEFAULT_CUTOFFS,
    reference: str = "labels",
    n_boot: int = 1000,
    seed: int = 0,
) -> CutoffTable:
    """Measure accepting answers at or above each confidence cut-off.

    Every sequence has one entry per answer.

    Args:
        probabilities: Probability of the answer given. For a "no" that is
            ``1 - P(yes)``. None or NaN means there is nothing to gate on, so
            the row is escalated at every cut-off, even 0.
        answers: The model's answers. None means it gave none, which counts
            as a mistake; its probability must be None or NaN.
        gold: The reference answers, of the same type as ``answers``.
        case_ids: The case each answer belongs to. Answers about one case tend
            to be wrong together, so the bound resamples cases. Default: every
            row is its own case.
        by: A group per answer, such as its question id or its gold class.
            Adds one table per group, in ``by`` on the result, each the same
            as calling this function on that group's rows alone.
        cutoffs: Cut-offs to report, each in [0, 1].
        reference: What ``gold`` holds: ``"labels"``, or ``"judge"`` for
            another model's answers. It changes only the words in
            ``table()``: a difference from a judge reads "disagree", not "wrong".
        n_boot: Number of bootstrap resamples.
        seed: Random seed; the same seed gives the same bounds.

    Returns:
        A CutoffTable. ``table.rows`` has one CutoffRow per cut-off,
        ``table.by[group].rows`` the same for a group, and ``table.table()``
        prints them.

        ``error_upper`` is the 95th percentile of the error rate over
        ``bootstrap_ci`` resamples. With no mistakes among the accepted
        answers every resample has none either, so the bound is 3 / (cases
        accepted), at most 1: the rule of three.

    Raises:
        ValueError: If the sequences differ in length, a probability or
            cut-off is outside [0, 1], a gold answer is None, an answer and
            its gold have different types, or a yes/no answer has a
            probability below 0.5.
    """
    if reference not in _WORDS:
        raise ValueError(f"reference must be one of {sorted(_WORDS)}, got {reference!r}")
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1:
        raise ValueError(f"probabilities must hold one number per answer, got shape {p.shape}")
    n = p.size
    ids = range(n) if case_ids is None else case_ids
    _check_lengths(probabilities=p, answers=answers, gold=gold, case_ids=ids, by=ids if by is None else by)
    correct = _correct(answers, gold)
    _check_probabilities(p, answers)
    cutoffs = tuple(cutoffs)
    _check_unit_interval(cutoffs, "cutoffs")

    # Case ids can be any hashable, so number them in order of appearance.
    numbers: Dict[Hashable, int] = {}
    docs = [numbers.setdefault(c, len(numbers)) for c in ids]

    def build(rows: Sequence[int], **kw: Any) -> CutoffTable:
        records = [_record(docs[i], correct[i], p[i]) for i in rows]
        return CutoffTable(_rows_with_bounds(records, cutoffs, n_boot, seed), len(records), reference, **kw)

    groups: Dict[Hashable, List[int]] = {}
    for i, name in enumerate(() if by is None else by):
        groups.setdefault(name, []).append(i)
    return build(range(n), by={name: build(rows) for name, rows in groups.items()})


def disagreements(answers: Sequence[Any], gold: Sequence[Any], case_ids: Sequence[Hashable]) -> List[Hashable]:
    """The case id of each answer that differs from its gold answer, in input order.

    A None answer is not listed: there is no answer to compare. A case with
    several differing answers is listed once per answer.

    Raises:
        ValueError: If the sequences differ in length, a gold answer is None,
            or an answer and its gold have different types.
    """
    _check_lengths(answers=answers, gold=gold, case_ids=case_ids)
    correct = _correct(answers, gold)
    return [c for c, a, ok in zip(case_ids, answers, correct) if a is not None and not ok]


def _check_lengths(**columns: Sequence[Any]) -> None:
    lengths = {name: len(column) for name, column in columns.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Every sequence needs one entry per answer, got lengths {lengths}")


def _kind(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    return "str" if isinstance(value, str) else "other"


def _correct(answers: Sequence[Any], gold: Sequence[Any]) -> List[bool]:
    """Whether each answer equals gold. Types must match: "true" against True would count as wrong."""
    for i, (a, g) in enumerate(zip(answers, gold)):
        if g is None:
            raise ValueError(f"Row {i} has no gold answer; leave out rows that were not labelled")
        if a is not None and _kind(a) != _kind(g):
            raise ValueError(f"Row {i}: answer {a!r} and gold {g!r} have different types")
    return [a is not None and bool(a == g) for a, g in zip(answers, gold)]


def _check_probabilities(p: np.ndarray, answers: Sequence[Any]) -> None:
    lowest_yes_no = 0.5 - sum_tolerance(2) / 2  # P(yes) and P(no) may sum to just under 1
    for i, (x, a) in enumerate(zip(p, answers)):
        if np.isnan(x):
            continue
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"Row {i}: probability must be in [0, 1], got {x}")
        if a is None:
            raise ValueError(f"Row {i} has a probability but no answer")
        if _kind(a) == "bool" and x < lowest_yes_no:
            raise ValueError(
                f"Row {i}: a yes/no answer cannot have probability {x}; pass the probability "
                "of the answer given, which is 1 - P(yes) for a False"
            )


def _record(doc: int, correct: bool, p: float) -> Dict[str, Any]:
    """One answer as a ``decision_metrics`` record with two options: the answer given, anything else.

    A row with nothing to gate on gets confidence -1, below every cut-off. A
    ``None`` distribution would escalate it too, but would count it as a
    mistake even when its answer is right.
    """
    return {"doc": doc, "gold": 0 if correct else 1, "probs": [-1.0, -2.0] if np.isnan(p) else [p, 0.0]}


def _rows_with_bounds(
    records: List[Dict[str, Any]], cutoffs: Sequence[float], n_boot: int, seed: int
) -> List[CutoffRow]:
    res = {"fields": {"answers": {"kind": "choice", "labels": ["given", "other"], "records": records}}}
    measured = accept_or_escalate(res, taus=cutoffs).fields["answers"]["rows"]
    a = arrays_from_result(res)["answers"]

    def error_rates(sample: DecisionArrays) -> Dict[str, float]:
        conf, wrong = sample.conf, ~sample.correct
        accepted = [conf >= c for c in cutoffs]
        return {str(i): float(wrong[acc].mean()) for i, acc in enumerate(accepted) if acc.any()}

    # The high end of a 90% two-sided interval is a 95% one-sided bound.
    bounds = bootstrap_ci(a, error_rates, n_boot=n_boot, seed=seed, alpha=0.1)

    rows = []
    for i, m in enumerate(measured):
        errors_accepted = m["errors_total"] - m["errors_escalated"]
        error_rate = error_upper = None
        if m["accepted"]:
            error_rate = errors_accepted / m["accepted"]
            error_upper = bounds[str(i)]["high"]
            if not errors_accepted:
                error_upper = min(1.0, 3 / np.unique(a.groups[a.conf >= m["tau"]]).size)
        rows.append(
            CutoffRow(
                cutoff=m["tau"],
                coverage=m["coverage"],
                accepted=m["accepted"],
                escalated=m["escalated"],
                error_rate=error_rate,
                error_upper=error_upper,
                errors_escalated=m["errors_escalated"],
                errors_total=m["errors_total"],
            )
        )
    return rows
