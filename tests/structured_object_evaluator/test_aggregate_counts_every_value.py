"""`aggregate` counts every value in a document once.

So `tp + fd + fn` is the number of values expected and `tp + fd + fa` the number
predicted, whatever was missing, extra, rejected or nested. The rule is stated in
docs/docs/Guides/Evaluation/understanding-results.md#how-aggregate-counts-values
"""

import random
from typing import Any, List, Optional, Union

import pytest

from stickler import (
    BulkStructuredModelEvaluator,
    ComparableField,
    StructuredModel,
    evaluate,
)
from stickler.comparators.bbox import BBoxIoUComparator
from stickler.decisions import Choice

METRICS = ("tp", "fd", "fa", "fn")


class Tax(StructuredModel):
    code: Optional[str] = None
    rate: Optional[int] = None


class Row(StructuredModel):
    sku: Optional[str] = None
    qty: Optional[int] = None
    tags: Optional[List[str]] = None
    taxes: Optional[List[Tax]] = None


class Address(StructuredModel):
    street: Optional[str] = None
    postcode: Optional[str] = None


class Order(StructuredModel):
    order_id: Optional[str] = None
    ship_to: Optional[Address] = None
    rows: Optional[List[Row]] = None


class Batch(StructuredModel):
    batch_id: Optional[str] = None
    sender: Optional[Address] = None
    orders: Optional[List[Order]] = None


def matrix(gt, pred):
    return gt.compare_with(pred, include_confusion_matrix=True)["confusion_matrix"]


def counts(node, which="aggregate"):
    return tuple(node[which][metric] for metric in METRICS)


def row(i, **changes):
    return Row(**{"sku": f"SKU-{i}{i}{i}", "qty": 100 * i + 7, **changes})


def values_in(value):
    """Counted from the plain data, not with the code under test."""
    if isinstance(value, dict):
        return sum(values_in(v) for k, v in value.items() if k != "extra_fields")
    if isinstance(value, list):
        return sum(values_in(v) for v in value)
    return value is not None


@pytest.mark.parametrize(
    "predicted, expected",
    [
        pytest.param([row(1), row(2), row(3)], (6, 0, 0, 0), id="perfect"),
        pytest.param([row(1), row(2)], (4, 0, 0, 2), id="one-missing"),
        pytest.param([row(1)], (2, 0, 0, 4), id="two-missing"),
        pytest.param([], (0, 0, 0, 6), id="all-missing"),
        pytest.param(None, (0, 0, 0, 6), id="no-list"),
        pytest.param(
            [row(1), row(2), row(3), row(4)], (6, 0, 2, 0), id="one-extra"
        ),
        # `sku` agrees, but the item is rejected, so it earns no credit.
        pytest.param([row(1), row(2), row(3, qty=9)], (4, 2, 0, 0), id="rejected"),
        pytest.param([row(1, qty=9), row(2, qty=8)], (0, 4, 0, 2), id="all-rejected"),
        pytest.param(
            [row(1), row(2), row(3, qty=None, sku="zz")],
            (4, 1, 0, 1),
            id="rejected-with-fewer-values",
        ),
    ],
)
def test_a_list_of_three_two_value_rows(predicted, expected):
    gt = Order(rows=[row(1), row(2), row(3)])
    cm = matrix(gt, Order(rows=predicted))
    assert counts(cm["fields"]["rows"]) == expected
    assert counts(cm) == expected


def test_rows_missing_from_a_list_inside_a_list_item_are_counted():
    """Neither node showed these, so the documented check for mistakes passed."""

    def batch(rows):
        return Batch(
            orders=[
                Order(
                    order_id=f"order {n}",
                    ship_to=Address(street=f"{n} High St", postcode=f"AB{n}"),
                    rows=[row(i) for i in range(1, rows + 1)],
                )
                for n in (1, 2)
            ]
        )

    for kept in (3, 2, 1):
        cm = matrix(batch(4), batch(kept))
        assert counts(cm, "overall") == (2, 0, 0, 0)
        assert counts(cm)[3] == 2 * 2 * (4 - kept)


def test_an_object_missing_on_one_side_counts_its_values():
    full, empty = Batch(sender=Address(street="a", postcode="b")), Batch()
    assert counts(matrix(full, empty)) == (0, 0, 0, 2)
    assert counts(matrix(empty, full)) == (0, 0, 2, 0)
    assert counts(matrix(full, empty), "overall") == (0, 0, 0, 1)


def test_a_field_inside_the_list_counts_matched_items_only():
    cm = matrix(Order(rows=[row(1), row(2)]), Order(rows=[row(1)]))
    assert counts(cm["fields"]["rows"]["fields"]["sku"]) == (1, 0, 0, 0)
    assert counts(cm["fields"]["rows"]) == (2, 0, 0, 2)


def _random_batch(rng):
    text = lambda: rng.choice([None, "alpha one", "bravo two", "kilo", "xray 9"])  # noqa: E731
    number = lambda: rng.choice([None, 3, 41, 507, 888])  # noqa: E731

    def some(make, most):
        return rng.choice([None, [make() for _ in range(rng.randint(0, most))]])

    def address():
        return rng.choice([None, Address(street=text(), postcode=text())])

    def item():
        return Row(
            sku=text(),
            qty=number(),
            tags=some(lambda: rng.choice("abc"), 3),
            taxes=some(lambda: Tax(code=text(), rate=number()), 2),
        )

    def order():
        return Order(order_id=text(), ship_to=address(), rows=some(item, 3))

    return Batch(batch_id=text(), sender=address(), orders=[order() for _ in range(3)])


def _damaged(value, rng):
    if isinstance(value, dict):
        return {k: _damaged(v, rng) for k, v in value.items() if k != "extra_fields"}
    if isinstance(value, list):
        return [_damaged(v, rng) for v in value if rng.random() > 0.2]
    if isinstance(value, int):
        return rng.choice([value] * 6 + [999])
    return value


@pytest.mark.parametrize("seed", range(150))
def test_the_totals_are_the_values_on_each_side(seed):
    rng = random.Random(seed)
    gt = _random_batch(rng)
    pred = (
        _random_batch(rng)
        if seed % 3 == 0
        else Batch(**_damaged(gt.model_dump(), rng))
    )
    tp, fd, fa, fn = counts(matrix(gt, pred))
    assert tp + fd + fn == values_in(gt.model_dump())
    assert tp + fd + fa == values_in(pred.model_dump())


def test_a_box_read_as_one_value_counts_once():
    class Detection(StructuredModel):
        label: str
        box: List[float] = ComparableField(comparator=BBoxIoUComparator())

    class Frame(StructuredModel):
        items: List[Detection]

    one = Detection(label="car", box=[0, 0, 10, 10])
    two = Detection(label="bicycle", box=[50, 50, 60, 60])
    assert counts(matrix(Frame(items=[one, two]), Frame(items=[one]))) == (2, 0, 0, 2)


def test_a_decision_that_was_not_asked_is_not_counted_in_a_rejected_item():
    class Ticket(StructuredModel):
        title: str
        body: str
        urgent: Optional[str] = Choice(["yes", "no"], question="Urgent?", default=None)

    class Queue(StructuredModel):
        tickets: List[Ticket]

    gt = Queue(tickets=[Ticket(title="aaaa", body="bbbb")])
    pred = Queue(tickets=[Ticket(title="zzzz", body="yyyy", urgent="yes")])
    assert counts(matrix(gt, pred)) == (0, 2, 0, 0)


def test_mixed_shapes_in_an_open_field_count_every_value():
    class Holder(StructuredModel):
        key: str
        value: Any = None

    class Doc(StructuredModel):
        items: List[Holder]

    full = Address(street="a", postcode="b")
    gt = Doc(items=[Holder(key="kkkk", value=full), Holder(key="mmmm", value="text")])
    cm = matrix(gt, gt)
    assert counts(cm) == (5, 0, 0, 0)


def test_objects_of_different_classes_share_no_values():
    class Holder(StructuredModel):
        value: Union[Address, Tax, None] = None

    gt = Holder(value=Address(street="a", postcode="b"))
    assert counts(matrix(gt, Holder(value=Tax(code="a")))) == (0, 1, 0, 1)


def test_the_internal_count_is_not_published():
    def keys(node):
        if isinstance(node, dict):
            for key, child in node.items():
                yield key
                yield from keys(child)

    cm = matrix(Order(rows=[row(1), row(2)]), Order(rows=[row(1)]))
    assert "unopened" not in set(keys(cm))


def test_scores_overall_and_bulk_metrics_do_not_read_it():
    gt, pred = Order(rows=[row(1), row(2)]), Order(rows=[row(1)])
    result = gt.compare_with(pred, include_confusion_matrix=True)
    assert counts(result["confusion_matrix"]["fields"]["rows"], "overall") == (1, 0, 0, 1)

    evaluator = BulkStructuredModelEvaluator(target_schema=Order)
    evaluator.update(gt, pred)
    metrics = evaluator.compute().field_metrics
    assert (metrics["rows"]["tp"], metrics["rows"]["fn"]) == (1, 1)


def test_print_shows_both_counts_only_when_they_differ():
    gt = Order(order_id="o", rows=[row(1), row(2)])
    line = "every value: precision 1.000  recall 0.600  f1 0.750  (tp 3, fd 0, fa 0, fn 2"
    assert line in str(evaluate(gt, Order(order_id="o", rows=[row(1)])))
    assert "every value" not in str(evaluate(Order(order_id="o"), Order(order_id="p")))
