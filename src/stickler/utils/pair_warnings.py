"""Hold back a warning about a scored pair until the pair is known to be kept.

``HungarianMatcher`` scores every pair of two lists and keeps one per row. A
warning given while scoring may describe a pair that is then discarded, and
``warn_once`` would have none left for the real one. So the matcher collects
such warnings while it scores and emits those of the pairs it keeps.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, List, Optional

Emit = Callable[[], object]

_HELD: ContextVar[Optional[List[Emit]]] = ContextVar(
    "stickler_held_pair_warnings", default=None
)


def warn_if_kept(emit: Emit) -> None:
    """Call ``emit`` now, or leave it to the matcher that is scoring this pair.

    Every warning about a scored pair goes through here. ``emit`` may run after
    the scoring is over, so it must depend only on what it closes over.

    A ``ContextVar`` does not carry into a worker thread unless the work is run
    in a ``contextvars.copy_context()``; there ``emit`` is called at once.
    """
    held = _HELD.get()
    if held is None:
        emit()
    else:
        held.append(emit)


@contextmanager
def hold_pair_warnings() -> Iterator[List[Emit]]:
    """Collect the warnings given in the body, for the caller to emit or drop.

    The previous state is restored on exit, including when the body raises or
    an interrupt arrives as the set returns.
    """
    previous = _HELD.get()
    held: List[Emit] = []
    try:
        _HELD.set(held)
        yield held
    finally:
        _HELD.set(previous)
