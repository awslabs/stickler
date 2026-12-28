"""Announces the 1.3.0 change to how ``overall_score`` treats absent fields.

Until 1.3.0 a field absent on both sides counts as 1.0 at full weight. From
1.3.0 it carries no weight. ``ComparisonEngine`` notes, from the scores it
already has, whether that would move the result, and
``StructuredModel.compare_with`` warns once per process if so. Delete this
module, and every use of ``score_moves`` and ``raw_moves``, with the change.
"""

from contextvars import ContextVar, Token
from threading import Lock
from typing import Any, Dict, Optional

from stickler.utils import deprecation

from .threshold_rule import stacklevel_outside

_NOTICE_ID = "absent_on_both_sides_scoring"
_MESSAGE = (
    "overall_score changes in stickler 1.3.0: a field absent on both sides will "
    "carry no weight, where it now counts as 1.0. This comparison would score "
    "differently, usually lower. Before upgrading, re-check any threshold you "
    "apply to overall_score, matched or weighted_overall_score. Scores have not "
    "changed yet. This is shown once per process. See "
    "https://awslabs.github.io/stickler/Getting-Started/thresholds-and-metrics/"
    "#sparse-objects"
)

_EMITTING = Lock()

#: True inside a ``compare_with()`` call, so the calls it makes stay silent.
_COMPARING: ContextVar[bool] = ContextVar("stickler_comparing", default=False)


def enter_comparison() -> Optional[Token]:
    """A token if this ``compare_with()`` call may warn, else None.

    None for a call made by another ``compare_with()``, and once the notice has
    been shown.
    """
    if (_NOTICE_ID, "") in deprecation._warned or _COMPARING.get():
        return None
    return _COMPARING.set(True)


def leave_comparison(token: Optional[Token]) -> None:
    """End the call :func:`enter_comparison` opened."""
    if token is not None:
        _COMPARING.reset(token)


def warn_score_change() -> None:
    """Emit the notice, attributed to the first caller outside stickler."""
    # The lock keeps it to one when threads compare at the same time.
    with _EMITTING:
        deprecation.warn_once(
            _NOTICE_ID,
            "",
            _MESSAGE,
            FutureWarning,
            stacklevel=stacklevel_outside(through_warn_once=True),
        )


class ScoreChange:
    """Whether leaving out absent-on-both fields would move one object's score.

    The change only ever lowers a part of the score, except for an object whose
    absent fields all have zero weight, so parts that move do not cancel out.
    """

    __slots__ = ("absent_weight", "absent", "present_weight", "present", "lost")

    def __init__(self) -> None:
        self.absent_weight = 0.0
        self.absent = False
        self.present_weight = 0.0
        self.present = False
        self.lost = False

    def add(self, field_result: Dict[str, Any], score: float, weight: float) -> None:
        """Note one scored field."""
        if field_result["overall"].get("tn"):
            self.absent = True
            self.absent_weight += weight
            return
        self.present = True
        self.present_weight += weight
        if score < 1.0 and weight > 0:
            self.lost = True

    def moves(self) -> bool:
        """Whether this object's own fields move its ``compare_with()`` score."""
        if not self.absent:
            return False
        if not self.present:
            return self.absent_weight == 0  # 0.0 becomes 1.0
        if self.absent_weight == 0:
            return False
        return self.lost or self.present_weight == 0
