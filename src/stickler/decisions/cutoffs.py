"""Cut-off tables from plain arrays: what each confidence cut-off buys, with an error bound.

``accept_or_escalate`` measures a run Stickler evaluated. ``cutoff_table``
measures answers something else already scored: the caller passes one
probability, answer and gold answer per row, and no Stickler model is needed.
It adds an upper bound on the error rate and one table per group.
"""

from dataclasses import dataclass, field
from numbers import Number
from typing import Any, Dict, Hashable, List, Optional, Sequence

import numpy as np

from .arrays import CONF_DECIMALS
from .escalate import DEFAULT_TAUS, _check_unit_interval
from .normalize import sum_tolerance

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
    """A cut-off table over every row, and one per group in ``by``.

    ``exact`` is False when some case has several rows, which makes
    ``error_upper`` an approximation.
    """

    rows: List[CutoffRow]
    n_total: int
    reference: str = "labels"
    by: Dict[Hashable, "CutoffTable"] = field(default_factory=dict)
    exact: bool = True

    def table(self) -> str:
        """A plain-text table: every row first, then one block per group."""
        among, mistakes = _WORDS[self.reference]
        sent = f"{mistakes} escalated"
        lines: List[str] = []
        for name, t in [("all", self), *self.by.items()]:
            lines.append(f"{name}  (n={t.n_total})")
            lines.append(f"  cut-off  {'accepted':>14}  {among}  upper bound  {sent}")
            for r in t.rows:
                accepted = f"{_pct(r.coverage)} ({r.accepted})"
                lines.append(
                    f"  {r.cutoff:<7.12g}  {accepted:>14}  {_pct(r.error_rate):>{len(among)}}  "
                    f"{_pct(r.error_upper):>11}  {f'{r.errors_escalated} / {r.errors_total}':>{len(sent)}}"
                )
            lines.append("")
        kind = "exact" if self.exact else "approximate: some cases have several rows"
        lines.append(f"upper bound: 95% one-sided, {kind}")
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
    cutoffs: Sequence[float] = DEFAULT_TAUS,
    reference: str = "labels",
) -> CutoffTable:
    """Measure accepting answers at or above each confidence cut-off.

    Every sequence has one entry per answer.

    Probabilities and cut-offs are compared after rounding to 12 decimals, so
    0.3 * 3 meets a cut-off of 0.9. A router that escalates a range with both
    ends included and does not round, such as a Strands Evals ``Band``, sends
    the same rows when each end that comes from a cut-off is moved 5e-13 into
    the range.

    Args:
        probabilities: Probability of the answer given. For a "no" that is
            ``1 - P(yes)``. None or NaN means there is nothing to gate on, so
            the row is escalated at every cut-off, even 0.
        answers: The model's answers. None, NaN or ``pd.NA`` means it gave none,
            which counts as a mistake; its probability must be None or NaN. Pass
            yes/no answers as True and False: only those are checked against
            a probability of the wrong side.
        gold: The reference answers, of the same type as ``answers``.
        case_ids: The case each answer belongs to. Answers about one case tend
            to be wrong together, so the bound counts cases, not rows.
            Default: every row is its own case.
        by: A group per answer: its question id, or the answer given. Adds one
            table per group, in ``by`` on the result, each the same as calling
            this function on that group's rows alone. None, NaN and ``pd.NA``
            are one group, ``None``. Grouping by gold class is a diagnosis
            only: gold is unknown when an answer is routed.
        cutoffs: Cut-offs to report, each in [0, 1].
        reference: What ``gold`` holds: ``"labels"``, or ``"judge"`` for
            another model's answers. It changes only the words in
            ``table()``: a difference from a judge reads "disagree", not "wrong".

    Returns:
        A CutoffTable. ``table.rows`` has one CutoffRow per cut-off,
        ``table.by[group].rows`` the same for a group, and ``table.table()``
        prints them.

        ``error_upper`` is the one-sided 95% Clopper-Pearson bound: the
        highest error rate that would still give this few mistakes 5% of the
        time. With no mistakes in n cases it is ``1 - 0.05 ** (1 / n)``. It
        treats cases as independent and is exact with one row per case, as in
        a table for one question. With several rows per case it is an
        approximation: the same error rate over the number of cases, with the
        mistakes rounded up. That can be too low when a few cases hold most
        of the rows.

    Raises:
        ValueError: If the sequences differ in length, a probability or
            cut-off is outside [0, 1], a gold answer or case id is None or
            NaN, an answer and its gold have different types, a missing answer
            has a probability, a True or False answer has a probability below
            0.495 (0.5, less the rounding allowed in the two probabilities),
            ``by`` mixes True or False with numbers, or ``reference`` is
            unknown.
    """
    if reference not in _WORDS:
        raise ValueError(f"reference must be one of {sorted(_WORDS)}, got {reference!r}")
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1:
        raise ValueError(f"probabilities must hold one number per answer, got shape {p.shape}")
    n = p.size
    ids = range(n) if case_ids is None else case_ids
    _check_lengths(probabilities=p, answers=answers, gold=gold, case_ids=ids, by=ids if by is None else by)
    _check_case_ids(ids)
    correct = np.array(_correct(answers, gold), dtype=bool)
    _check_probabilities(p, answers)
    cutoffs = tuple(cutoffs)  # read once: a generator would be used up by the check
    _check_unit_interval(cutoffs, "cutoffs")
    cutoffs = tuple(round(float(c), CONF_DECIMALS) for c in cutoffs)

    # Case ids can be any hashable, so number them in order of appearance.
    numbers: Dict[Hashable, int] = {}
    cases = np.array([numbers.setdefault(c, len(numbers)) for c in ids], dtype=int)
    conf = np.round(p, CONF_DECIMALS)

    def build(rows: Sequence[int], **kw: Any) -> CutoffTable:
        idx = np.array(rows, dtype=int)
        table_rows = [_row(c, conf[idx], ~correct[idx], cases[idx]) for c in cutoffs]
        exact = np.unique(cases[idx]).size == len(idx)
        return CutoffTable(table_rows, len(idx), reference, exact=exact, **kw)

    groups: Dict[Hashable, List[int]] = {}
    for i, name in enumerate(() if by is None else _group_names(by)):
        groups.setdefault(name, []).append(i)
    return build(range(n), by={name: build(rows) for name, rows in groups.items()})


def disagreements(answers: Sequence[Any], gold: Sequence[Any], case_ids: Sequence[Hashable]) -> List[Hashable]:
    """The case id of each answer that differs from its gold answer, in input order.

    A None or NaN answer is not listed: there is no answer to compare. A case
    with several differing answers is listed once per answer.

    Raises:
        ValueError: If the sequences differ in length, a gold answer or case
            id is None or NaN, or an answer and its gold have different types.
    """
    _check_lengths(answers=answers, gold=gold, case_ids=case_ids)
    _check_case_ids(case_ids)
    correct = _correct(answers, gold)
    return [c for c, a, ok in zip(case_ids, answers, correct) if not _missing(a) and not ok]


def _check_lengths(**columns: Sequence[Any]) -> None:
    lengths = {name: len(column) for name, column in columns.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Every sequence needs one entry per answer, got lengths {lengths}")


def _missing(value: Any) -> bool:
    """None, NaN or ``pd.NA``. pandas is optional, so ``pd.NA`` is known by its type name."""
    if value is None or type(value).__name__ == "NAType":
        return True
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _check_case_ids(case_ids: Sequence[Hashable]) -> None:
    for i, c in enumerate(case_ids):
        if _missing(c):
            raise ValueError(f"Row {i} has no case id; rows without one would count as a single case")


def _group_names(by: Sequence[Hashable]) -> List[Hashable]:
    """``by`` with every missing value as None: NaN never equals NaN, so each would be its own group."""
    names = [None if _missing(name) else name for name in by]
    flags = [isinstance(name, (bool, np.bool_)) for name in names]
    if any(flags) and any(isinstance(name, Number) and not flag for name, flag in zip(names, flags)):
        raise ValueError("by mixes True or False with numbers; True equals 1, so they would share a group")
    return names


def _kind(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    return "str" if isinstance(value, str) else "other"


def _correct(answers: Sequence[Any], gold: Sequence[Any]) -> List[bool]:
    """Whether each answer equals gold. Types must match: "true" against True would count as wrong."""
    for i, (a, g) in enumerate(zip(answers, gold)):
        if _missing(g):
            raise ValueError(f"Row {i} has no gold answer; leave out rows that were not labelled")
        if not _missing(a) and _kind(a) != _kind(g):
            raise ValueError(f"Row {i}: answer {a!r} and gold {g!r} have different types")
    return [not _missing(a) and bool(a == g) for a, g in zip(answers, gold)]


def _check_probabilities(p: np.ndarray, answers: Sequence[Any]) -> None:
    lowest_yes_no = 0.5 - sum_tolerance(2) / 2  # P(yes) and P(no) may sum to just under 1
    for i, (x, a) in enumerate(zip(p, answers)):
        if np.isnan(x):
            continue
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"Row {i}: probability must be in [0, 1], got {x}")
        if _missing(a):
            raise ValueError(f"Row {i} has a probability but no answer")
        if _kind(a) == "bool" and x < lowest_yes_no:
            raise ValueError(
                f"Row {i}: a yes/no answer cannot have probability {x}; pass the probability "
                "of the answer given, which is 1 - P(yes) for a False"
            )


def _row(cutoff: float, conf: np.ndarray, wrong: np.ndarray, cases: np.ndarray) -> CutoffRow:
    accept = conf >= cutoff  # False for NaN
    accepted, errors = int(accept.sum()), int(wrong[accept].sum())
    error_upper = None
    if accepted:
        n = np.unique(cases[accept]).size
        error_upper = _binomial_upper(-(-errors * n // accepted), n)  # rounded up; errors itself when n == accepted
    return CutoffRow(
        cutoff=cutoff,
        coverage=accepted / len(conf) if len(conf) else None,
        accepted=accepted,
        escalated=len(conf) - accepted,
        error_rate=errors / accepted if accepted else None,
        error_upper=error_upper,
        errors_escalated=int(wrong.sum()) - errors,
        errors_total=int(wrong.sum()),
    )


def _binomial_upper(k: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound for k mistakes in n: the rate p where P(X <= k) is 0.05.

    Found by bisection, because scipy is not a runtime dependency.
    """
    if k == n:
        return 1.0
    i = np.arange(1, k + 1)
    log_choose = np.concatenate([[0.0], np.cumsum(np.log((n - i + 1) / i))])
    i = np.arange(k + 1)
    low, high = k / n, 1.0
    for _ in range(50):
        p = (low + high) / 2
        if np.exp(log_choose + i * np.log(p) + (n - i) * np.log1p(-p)).sum() > 0.05:
            low = p
        else:
            high = p
    return high
