"""The 1.3.0 notice fires once, and only for a score the new rule would move.

From 1.3.0 a field absent on both sides carries no weight in ``overall_score``.
"""

import re
import threading
import time
import warnings
from pathlib import Path
from typing import List, Optional

import pytest

import stickler
from stickler import ComparableField, ExactComparator, StructuredModel
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.utils import deprecation


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch):
    monkeypatch.setattr(deprecation, "_warned", set())


def _exact(**kwargs):
    return ComparableField(comparator=ExactComparator(), default=None, **kwargs)


class Leaf(StructuredModel):
    match_threshold = 0.5
    a: Optional[str] = _exact()
    b: Optional[str] = _exact()
    c: Optional[str] = _exact()


class Mid(StructuredModel):
    leaf: Optional[Leaf] = ComparableField(default=None, threshold=0.1)
    name: str = _exact()


class Root(StructuredModel):
    mid: Mid = ComparableField(threshold=0.1)


class Items(StructuredModel):
    items: List[Leaf] = ComparableField()


class ClippedItems(StructuredModel):
    items: List[Leaf] = ComparableField(clip_under_threshold=True)


class ClippedHolder(StructuredModel):
    inner: ClippedItems = ComparableField(threshold=0.1)
    name: str = _exact()


class Weightless(StructuredModel):
    a: Optional[str] = _exact()
    b: Optional[str] = _exact(weight=0.0)


HALF = (Leaf(a="x", b="y"), Leaf(a="x", b="n"))  # 0.667 today, 0.5 from 1.3.0


def _notices(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w for w in caught if "1.3.0" in str(w.message)]


@pytest.mark.parametrize(
    "gt, pred",
    [
        pytest.param(*HALF, id="own-field"),
        pytest.param(Leaf(a="x"), Leaf(), id="missed"),
        pytest.param(Leaf(), Leaf(a="x"), id="invented"),
        pytest.param(Items(items=[HALF[0]]), Items(items=[HALF[1]]), id="list-item"),
        pytest.param(
            Root(mid=Mid(leaf=HALF[0], name="n")),
            Root(mid=Mid(leaf=HALF[1], name="n")),
            id="nested-two-deep",
        ),
        # The pair is rejected, but a nested model's score does not clip it.
        pytest.param(
            ClippedHolder(inner=ClippedItems(items=[Leaf(a="x")]), name="n"),
            ClippedHolder(inner=ClippedItems(items=[Leaf(a="y")]), name="n"),
            id="nested-clipped-list-item",
        ),
    ],
)
def test_fires_when_the_score_would_move(gt, pred):
    (notice,) = _notices(lambda: gt.compare_with(pred))
    assert notice.category is FutureWarning
    assert "re-check any threshold" in str(notice.message)
    assert notice.filename == __file__


@pytest.mark.parametrize(
    "gt, pred",
    [
        pytest.param(Leaf(a="x"), Leaf(a="x"), id="perfect"),
        pytest.param(Leaf(), Leaf(), id="all-absent"),
        pytest.param(
            Leaf(a="x", b="y", c="z"), Leaf(a="x", b="n", c="z"), id="nothing-absent"
        ),
        pytest.param(Weightless(a="x"), Weightless(a="y"), id="absent-has-no-weight"),
        # A nested object's score already leaves its absent fields out.
        pytest.param(
            Mid(leaf=HALF[0], name="n"), Mid(leaf=HALF[1], name="n"), id="nested-once"
        ),
        # The pair is below `match_threshold`, so it is clipped to 0.0 either way.
        pytest.param(
            ClippedItems(items=[Leaf(a="x")]),
            ClippedItems(items=[Leaf(a="y")]),
            id="clipped-list-item",
        ),
        # The accepted pair is perfect; only the clipped one would move.
        pytest.param(
            ClippedItems(items=[Leaf(a="x", b="y", c="z"), Leaf(a="p")]),
            ClippedItems(items=[Leaf(a="x", b="y", c="z"), Leaf(a="q")]),
            id="clipped-beside-accepted",
        ),
    ],
)
def test_silent_when_the_score_would_not_move(gt, pred):
    calls = (
        lambda: gt.compare_with(pred),
        lambda: gt.compare_with(
            pred, document_non_matches=True, document_field_comparisons=True
        ),
        lambda: gt.compare_with(pred, evaluator_format=True),
    )
    for call in calls:
        assert _notices(call) == []


def test_fires_once_per_process_across_entry_points():
    evaluator = BulkStructuredModelEvaluator(target_schema=Leaf)

    def run():
        for index in range(5):
            evaluator.update(*HALF, f"doc-{index}")
        stickler.evaluate(*HALF)
        HALF[0].compare_with(HALF[1])

    assert len(_notices(run)) == 1


def test_fires_once_across_threads(monkeypatch):
    shown = []
    start = threading.Barrier(8)

    def slow_warn(message, *args, **kwargs):
        # Holds the gap between "not warned yet" and "warned" open.
        time.sleep(0.05)
        shown.append(str(message))

    def compare():
        start.wait()
        HALF[0].compare_with(HALF[1])

    monkeypatch.setattr(deprecation.warnings, "warn", slow_warn)
    threads = [threading.Thread(target=compare) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len([m for m in shown if "1.3.0" in m]) == 1


def test_the_documented_filter_silences_it():
    changelog = Path(__file__).parents[2] / "CHANGELOG.md"
    (message,) = re.findall(
        r'filterwarnings\("ignore", message="(overall_score changes[^"]*)"\)',
        changelog.read_text(encoding="utf-8"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=message)
        assert HALF[0].compare_with(HALF[1])["overall_score"] == pytest.approx(2 / 3)


def test_message_links_to_sparse_objects_docs():
    (notice,) = _notices(lambda: HALF[0].compare_with(HALF[1]))
    assert (
        "https://awslabs.github.io/stickler/Guides/Best-Practices/#sparse-objects"
        in str(notice.message)
    )
