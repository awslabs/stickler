"""Documents compared from several threads score as they do from one."""

import datetime
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel

import stickler
from stickler import StructuredModel


@pytest.fixture(autouse=True)
def _switch_often():
    # At the default 5 ms interval, threads rarely meet inside one call.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield
    sys.setswitchinterval(interval)


def _model():
    """A new class each time, so its inferred configuration is not cached yet."""

    class Part(BaseModel):
        code: str
        weight: float

    class Line(BaseModel):
        name: str
        quantity: int
        parts: List[Part] = []

    class Order(BaseModel):
        customer: str
        placed: Optional[datetime.date] = None
        tags: List[str] = []
        lines: List[Line] = []
        extra: Dict[str, Any] = {}

    return Order


def _documents(count=25):
    rng = random.Random(7)

    def word():
        return "".join(rng.choices("abcd", k=5))

    def document():
        return {
            "customer": word(),
            "placed": datetime.date(2026, 1, rng.randint(1, 28)),
            "tags": [word() for _ in range(rng.randint(4, 10))],
            "lines": [
                {
                    "name": word(),
                    "quantity": rng.randint(1, 3),
                    "parts": [
                        {"code": word(), "weight": rng.randint(1, 3)} for _ in range(3)
                    ],
                }
                for _ in range(rng.randint(4, 8))
            ],
            "extra": {"notes": [{"a": word(), "b": word()} for _ in range(3)]},
        }

    return [(document(), document()) for _ in range(count)]


def _evaluate(model, pair):
    result = stickler.evaluate(*(model(**data) for data in pair))
    return result.model_dump(), result.raw, result.non_matches


def _compare_with(model, pair):
    schema = StructuredModel.from_pydantic(model)
    gt, pred = (schema(**data) for data in pair)
    return gt.compare_with(
        pred,
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )


@pytest.mark.parametrize("score", [_evaluate, _compare_with])
def test_threads_score_as_one_thread_does(score):
    pairs = _documents()
    serial, threaded = _model(), _model()
    expected = [repr(score(serial, pair)) for pair in pairs]
    with ThreadPoolExecutor(8) as pool:
        actual = list(pool.map(lambda pair: repr(score(threaded, pair)), pairs))
    assert actual == expected
