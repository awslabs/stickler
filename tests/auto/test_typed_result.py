"""The typed `EvalResult`: a fixed shape that agrees with the dict it is built from.

Regenerate the schema snapshot after an intended change:
    python tests/auto/test_typed_result.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional

import pytest
from pydantic import BaseModel

import stickler
from stickler import ComparableField, EvalResult, StructuredModel
from stickler.decisions import Noul
from stickler.results import Counts, FieldComparison, FieldResult, derived_metrics

DOCS = Path(__file__).resolve().parents[2] / "docs/docs/API-Reference"
SCHEMA = DOCS / "eval-result.schema.json"


class Address(StructuredModel):
    street: str = ComparableField(threshold=0.8)
    city: str = ComparableField(threshold=0.9)


class Item(StructuredModel):
    match_threshold = 0.5
    name: str = ComparableField(threshold=0.9)
    qty: int = ComparableField(threshold=1.0)
    origin: Optional[Address] = ComparableField(default=None, threshold=0.4)


class Order(StructuredModel):
    vendor: str = ComparableField(threshold=0.8, weight=2.0)
    billing: Optional[Address] = ComparableField(default=None)
    items: List[Item] = ComparableField(default=[])


HOME = {"street": "12 Main Street", "city": "Boston"}


def order(**changes) -> Order:
    data = {
        "vendor": "Acme",
        "billing": HOME,
        "items": [{"name": "cable", "qty": 5}, {"name": "lamp", "qty": 1}],
    }
    return Order.from_json({**data, **changes})


@pytest.fixture
def result() -> EvalResult:
    """One wrong nested value, one missing item, one undeclared key."""
    return stickler.evaluate(
        order(),
        order(
            billing={**HOME, "city": "Denver"},
            items=[{"name": "cable", "qty": 5}],
            surprise="x",
        ),
        doc_id="o-1",
    )


def schema_text() -> str:
    schema = EvalResult.model_json_schema(mode="serialization")
    return json.dumps(schema, indent=2) + "\n"


# --- agreement with the dict -------------------------------------------------


def test_typed_numbers_equal_the_dict(result):
    cm = result.raw["confusion_matrix"]
    for name in ("overall", "aggregate"):
        counts = getattr(result, name)
        dumped = counts.model_dump(exclude={"precision", "recall", "f1", "accuracy"})
        assert {k: cm[name][k] for k in dumped} == dumped
        assert counts.f1 == cm[name]["derived"]["cm_f1"]
        assert counts.precision == cm[name]["derived"]["cm_precision"]
        assert counts.recall == cm[name]["derived"]["cm_recall"]
        assert counts.accuracy == cm[name]["derived"]["cm_accuracy"]
    assert result.f1 == result.overall.f1
    for name, score in result.raw["field_scores"].items():
        assert result[name].threshold_applied_score == score
    city = cm["fields"]["billing"]["fields"]["city"]
    assert result["billing.city"].overall.fd == city["overall"]["fd"] == 1


def test_raw_keeps_its_keys(result):
    """Rows are requested for the typed result, and must not leak into `raw`."""
    assert "field_comparisons" not in result.raw
    assert "non_matches" not in result.raw


def test_undeclared_keys_count_in_overall_only(result):
    declared = sum(f.overall.fa for p, f in result.fields.items() if "." not in p)
    assert (result.overall.fa, declared) == (1, 0)


@pytest.mark.parametrize("recall_with_fd,recall", [(False, 0.5), (True, 0.25)])
def test_derived_metrics(recall_with_fd, recall):
    got = derived_metrics(tp=1, fp=3, fn=1, tn=0, fd=2, recall_with_fd=recall_with_fd)
    assert (got["cm_precision"], got["cm_recall"]) == (0.25, recall)
    assert set(derived_metrics(0, 0, 0, 0).values()) == {0.0}


# --- fixed shape -------------------------------------------------------------


def test_every_declared_path_is_present_without_data():
    empty = stickler.evaluate(order(billing=None, items=[]), order(billing=None, items=[]))
    full = stickler.evaluate(order(), order())
    assert list(empty.fields) == list(full.fields)
    city = empty["billing.city"]
    assert city.threshold_applied_score is None
    assert city.overall == Counts()
    assert (city.kind, city.threshold) == ("value", 0.9)


def test_kind_comes_from_the_model(result):
    kinds = {p: result[p].kind for p in ("vendor", "billing", "items", "items.qty")}
    assert kinds == {
        "vendor": "value",
        "billing": "object",
        "items": "list",
        "items.qty": "value",
    }


def test_a_path_found_only_in_the_data_is_kept():
    class Note(StructuredModel):
        text: str = ComparableField()

    class Holder(StructuredModel):
        value: Any = ComparableField(default=None)
        after: str = ComparableField(default="a")

    result = stickler.EvalResult(
        Holder(value=Note(text="a")).compare_with(
            Holder(value=Note(text="b")), include_confusion_matrix=True
        ),
        stickler.eval_for(Holder),
    )
    assert list(result.fields) == ["value", "value.text", "after"]
    assert result["value.text"].kind is None


def test_fields_inside_a_list_have_counts_and_no_score():
    items = [{"name": "cable", "qty": 5, "origin": HOME}]
    result = stickler.evaluate(order(items=items), order(items=items))
    for path in ("items.name", "items.origin", "items.origin.city"):
        assert result[path].threshold_applied_score is None
        assert result[path].overall.tp == 1


@pytest.mark.parametrize("answer", [None, {"type": "noul", "noul": 0.9}])
def test_an_unasked_decision_has_no_score(answer):
    class Ticket(StructuredModel):
        title: str = ComparableField()
        urgent: Optional[bool] = Noul()

    unasked = Ticket.from_json({"title": "t", "urgent": None})
    predicted = Ticket.from_json({"title": "t", "urgent": answer})
    raw = unasked.compare_with(predicted, include_confusion_matrix=True)
    result = EvalResult(raw, stickler.eval_for(Ticket))
    assert "urgent" not in result.field_scores
    assert result["urgent"].threshold_applied_score is None


# --- finding things ----------------------------------------------------------


def test_failures(result):
    assert [(r.expected_key, r.expected_value) for r in result.failures] == [
        ("billing.city", "Boston"),
        ("items[1]", {"name": "lamp", "qty": 1, "origin": None}),
    ]
    assert result.failures[1].actual_key is None
    assert result.failures[1].schema_path == "items"


def test_every_row_points_at_a_field(result):
    assert {r.schema_path for r in result.field_comparisons} <= set(result.fields)


def test_a_mistyped_path_suggests_the_closest(result):
    with pytest.raises(KeyError, match="Did you mean 'billing.city'"):
        result["billing.cty"]
    assert "billing.city" in result
    assert "billing.cty" not in result


def test_print_shows_wrong_values_inside_nested_list_item():
    """A nested object inside a list item expands to leaf rows, so failures show it."""
    items = [{"name": "cable", "qty": 5, "origin": HOME}]
    wrong = [{**items[0], "origin": {**HOME, "city": "Denver"}}]
    result = stickler.evaluate(order(items=items), order(items=wrong))
    assert [(r.expected_key, r.expected_value, r.actual_value) for r in result.failures] == [
        ("items[0].origin.city", "Boston", "Denver")
    ]
    assert result.non_matches
    assert "items[0].origin.city" in str(result)
    assert "holds wrong values" not in str(result)


def test_print_caps_long_failure_lists():
    many = [{"name": f"part {i:04d}", "qty": i} for i in range(15)]
    text = str(stickler.evaluate(order(items=many), order(items=[])))
    assert "failures: " in text
    assert "more in result.failures" in text


def test_print_shows_a_dash_where_everything_is_correctly_empty():
    """A true negative gives F1 nothing to measure, so its 0.0 is not a score (#915)."""

    class Person(BaseModel):
        name: Optional[str] = None
        nick: Optional[str] = None

    result = stickler.evaluate(Person(name="Ada"), Person(name="Ada"))
    text = str(result)
    assert "precision 1.000  recall 1.000  f1 1.000  (tp 1," in text
    assert "  nick   1.000      -    0   0   0   0   1" in text
    assert result["nick"].f1 == 0.0  # the stored metric does not change

    text = str(stickler.evaluate(Person(), Person()))
    assert "precision -  recall -  f1 -  (tp 0, fd 0, fa 0, fn 0, tn 2)" in text

    text = str(stickler.evaluate(Person(name="Ada"), Person()))
    assert "precision 0.000  recall 0.000  f1 0.000  (tp 0," in text
    assert "  name   0.000  0.000    0   0   0   1   0" in text


def test_repr_stays_one_line(result):
    assert repr(result).startswith("EvalResult(overall_score=")
    assert "\n" not in repr(result)


# --- saving and compatibility ------------------------------------------------


def test_json_round_trip(result):
    loaded = EvalResult.model_validate_json(result.model_dump_json())
    assert loaded.model_dump() == result.model_dump()
    assert str(loaded) == str(result)
    assert loaded.failures == result.failures


def test_a_saved_result_keeps_the_version_that_scored_it(result, monkeypatch):
    assert result.stickler_version == stickler.__version__
    saved = result.model_dump_json()
    monkeypatch.setattr(stickler, "__version__", "99.0.0")
    assert EvalResult.model_validate_json(saved).stickler_version != "99.0.0"

    unlabelled = json.loads(saved)
    del unlabelled["stickler_version"]
    assert EvalResult.model_validate(unlabelled).stickler_version is None


def test_a_missing_object_saves_as_json():
    """`json.dumps` of the dict form raises here: it holds the live model."""
    result = stickler.evaluate(order(), order(billing=None))
    assert json.loads(result.model_dump_json())["fields"]["billing"]["overall"]["fn"]


@pytest.mark.parametrize("name", ["raw", "confusion_matrix", "non_matches", "explain"])
def test_a_loaded_result_raises_instead_of_looking_empty(result, name):
    loaded = EvalResult.model_validate_json(result.model_dump_json())
    with pytest.raises(AttributeError, match="not saved with a result"):
        value = getattr(loaded, name)
        value()


def test_results_stay_hashable_and_assignable(result):
    assert len({result, result}) == 1
    result.raw = {}
    result.f1 = 0.5
    result.confusion_matrix = {}
    assert (result.raw, result.f1, result.confusion_matrix) == ({}, 0.5, {})


# --- the published contract --------------------------------------------------


def test_schema_snapshot():
    assert SCHEMA.read_text(encoding="utf-8") == schema_text(), (
        "The public result shape changed. If intended, run "
        "`python tests/auto/test_typed_result.py` and review the diff."
    )


@pytest.mark.parametrize("model", [EvalResult, FieldResult, FieldComparison, Counts])
def test_every_field_is_documented(model: type[BaseModel]):
    fields = {**model.model_fields, **model.model_computed_fields}
    assert [n for n, f in fields.items() if not f.description] == []


def test_docs_page_examples_run():
    """Every block runs, prints what the page shows and has the values it claims."""
    page = (DOCS / "results.md").read_text(encoding="utf-8")
    script = "\n".join(re.findall(r"```python\n(.*?)```", page, re.S))
    script, claims = re.subn(
        r"^(result.*?)  # (.+)$", r"assert (\1) == \2", script, flags=re.M
    )
    assert claims == 3
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    report = page.split("print(result)\n```\n\n```text\n")[1].split("\n```")[0]
    assert done.stdout.startswith(report)
    assert "\nTrue False\n" in done.stdout  # the gate catches what `matched` misses


def test_docs_gate_catches_what_matched_and_failures_miss():
    """Both pages' `gate()` fails a matched document with an error on a named path."""
    pages = [DOCS / "results.md", DOCS.parent / "Guides/Evaluation/bulk-evaluation.md"]
    pattern = r"^def gate\(.*?\n\n\n"
    [source] = {re.search(pattern, p.read_text("utf-8"), re.S | re.M)[0] for p in pages}
    scope: dict = {}
    # Runs this repo's own docs code; no external input.
    exec(source, scope)  # nosec B102
    gate = scope["gate"]

    must_be_right = ["vendor", "billing", "billing.city"]
    must_be_right += ["items", "items.origin", "items.origin.city"]
    cable = {"name": "cable", "qty": 5}
    missing_item = stickler.evaluate(order(), order(items=[cable]))
    # A wrong value in an object inside a list item now gets a row in `failures`, and still fails `gate()`.
    nested_wrong = stickler.evaluate(
        order(items=[{**cable, "origin": HOME}]),
        order(items=[{**cable, "origin": {**HOME, "city": "Denver"}}]),
    )
    extra_item = stickler.evaluate(order(), order(items=[*order().items, cable]))
    null_on_both_sides = stickler.evaluate(order(billing=None), order(billing=None))
    # `vendor` is right, so only the `matched` term fails this one.
    unmatched = stickler.evaluate(order(), order(billing=None, items=[]))

    assert missing_item.matched and nested_wrong.matched and extra_item.matched
    assert [f.schema_path for f in nested_wrong.failures] == ["items.origin.city"]
    assert not gate(missing_item, must_be_right)
    assert not gate(nested_wrong, must_be_right)
    assert not gate(extra_item, must_be_right)
    assert gate(null_on_both_sides, must_be_right)
    assert not unmatched.matched and not gate(unmatched, ["vendor"])


@pytest.mark.parametrize("page", ["index.md", "Getting-Started/ultra-quick-start.md"])
def test_reports_shown_in_the_guides_are_current(page):
    text = (DOCS.parent / page).read_text(encoding="utf-8")
    pairs = re.findall(
        r"```python\n((?:(?!```).)*)```\n\n```text\n(EvalResult.*?)\n```", text, re.S
    )
    assert len(pairs) == 1
    code, report = pairs[0]
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.rstrip() == report, done.stderr


def test_dict_to_attribute_table_is_correct():
    """Both columns of "Coming from `compare_with()`" read the same value."""
    page = (DOCS / "results.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(raw\[.*?)` \| `(result.*?)` \|$", page, re.M)
    assert len(rows) == 7
    script = "\n".join(
        [
            re.search(r"## Example\n\n```python\n(.*?)```", page, re.S)[1],
            # The page's own pair has equal values in several columns, so a row
            # naming the wrong one would pass. Here they all differ.
            "home = Address(street='12 Main Street', city='Boston')",
            "items = [Item(description=d, quantity=1) for d in ('cable', 'lamp', 'desk', 'pen')]",
            "expected = Invoice(vendor='Acme Corporation', billing=home, items=items)",
            "predicted = Invoice(vendor='Acme Inc', items=items[:3],",
            "    billing=home.model_copy(update={'city': 'Denver'}))",
            "result = stickler.evaluate(expected, predicted)",
            "assert len({result.f1, result.precision, result.recall}) == 3",
            "cls = stickler.StructuredModel.from_pydantic(Invoice)",
            "raw = cls(**expected.model_dump()).compare_with(cls(**predicted.model_dump()),",
            "    include_confusion_matrix=True, document_field_comparisons=True)",
            *(f"assert {old} == {new}, {(old, new)!r}" for old, new in rows),
        ]
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


if __name__ == "__main__":
    SCHEMA.write_text(schema_text(), encoding="utf-8")
