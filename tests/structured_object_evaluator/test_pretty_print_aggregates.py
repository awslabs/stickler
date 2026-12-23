"""Aggregate highlighting must work without terminal colour (issue #784)."""

import re
from copy import deepcopy

import pytest

from stickler import StructuredModel
from stickler.structured_object_evaluator.bulk_structured_model_evaluator import (
    BulkStructuredModelEvaluator,
)
from stickler.structured_object_evaluator.utils import pretty_print


class Address(StructuredModel):
    city: str


class Person(StructuredModel):
    name: str
    address: Address


class Document(StructuredModel):
    owner: Person
    people: list[Person]
    owner_name: str


@pytest.fixture(params=["comparison", "evaluator", "bulk"])
def result(request):
    person = Person(name="Ada", address=Address(city="London"))
    document = Document(owner=person, people=[person], owner_name="Ada")
    if request.param == "bulk":
        evaluator = BulkStructuredModelEvaluator(target_schema=Document)
        evaluator.update(document, document)
        return evaluator.compute()
    return document.compare_with(
        document,
        include_confusion_matrix=True,
        evaluator_format=request.param == "evaluator",
    )


@pytest.mark.parametrize("use_color", [False, True])
def test_aggregate_highlighting_is_optional(result, use_color, monkeypatch, capsys):
    monkeypatch.setattr(pretty_print, "_supports_color", lambda: True)
    snapshot = deepcopy(pretty_print._normalize_results_format(result))

    pretty_print.print_evaluation_results(
        result, show_non_matches=False, use_color=use_color
    )
    highlighted = capsys.readouterr().out
    pretty_print.print_evaluation_results(
        result, show_non_matches=False, show_aggregates=False, use_color=use_color
    )
    plain = capsys.readouterr().out

    highlighted = re.sub(r"\x1b\[[0-9;]*m", "", highlighted)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", plain)
    assert "owner [aggregate]" in highlighted
    assert "people [aggregate]" in highlighted
    assert "owner_name [aggregate]" not in highlighted
    assert "[aggregate]" not in plain
    assert "{obj}" not in plain

    # Highlighting changes labels only, never values, ordering or the input.
    def content_lines(text):
        return [line.split() for line in text.splitlines() if set(line) != {"-"}]

    assert content_lines(highlighted.replace(" [aggregate]", "")) == content_lines(
        plain
    )
    assert pretty_print._normalize_results_format(result) == snapshot


@pytest.mark.parametrize("show_aggregates", [False, True])
def test_saved_report_matches_plain_terminal(
    result, show_aggregates, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(pretty_print, "_supports_color", lambda: True)
    options = {"show_non_matches": False, "show_aggregates": show_aggregates}
    pretty_print.print_evaluation_results(result, use_color=False, **options)
    terminal = capsys.readouterr().out
    output = tmp_path / "evaluation.txt"
    pretty_print.print_evaluation_results(result, output_file=output, **options)
    saved = output.read_text(encoding="utf-8")
    assert saved == terminal
    assert ("[aggregate]" in saved) is show_aggregates
    assert "\x1b[" not in saved
    assert capsys.readouterr().out == ""


def test_nested_bulk_containers_are_highlighted(capsys):
    person = Person(name="Ada", address=Address(city="London"))
    document = Document(owner=person, people=[person], owner_name="Ada")
    evaluator = BulkStructuredModelEvaluator(target_schema=Document)
    evaluator.update(document, document)
    pretty_print.print_evaluation_results(
        evaluator.compute(), show_non_matches=False, use_color=False
    )
    output = capsys.readouterr().out
    assert output.count("address [aggregate]") == 2
    assert "city [aggregate]" not in output
    assert "name [aggregate]" not in output


def test_hidden_confusion_matrix_does_not_print_aggregate_rows(result, capsys):
    pretty_print.print_evaluation_results(
        result, show_confusion_matrix=False, show_non_matches=False, use_color=False
    )
    assert "[aggregate]" not in capsys.readouterr().out


@pytest.mark.parametrize("show_aggregates", [False, True])
def test_filtering_out_children_preserves_parent_classification(
    result, show_aggregates, capsys
):
    pretty_print.print_confusion_matrix(
        result,
        field_filter="^owner$",
        show_aggregates=show_aggregates,
        use_color=False,
    )
    output = capsys.readouterr().out
    assert ("owner [aggregate]" in output) is show_aggregates
    assert "city" not in output
    assert "people" not in output


@pytest.mark.parametrize("show_aggregates", [False, True])
def test_long_aggregate_label_keeps_numeric_columns_aligned(show_aggregates, capsys):
    class Invoice(StructuredModel):
        billing_contact_details: Address
        reference: str

    invoice = Invoice(billing_contact_details=Address(city="London"), reference="INV-1")
    result = invoice.compare_with(
        invoice, include_confusion_matrix=True, evaluator_format=True
    )
    pretty_print.print_confusion_matrix(
        result, show_aggregates=show_aggregates, use_color=False
    )
    lines = capsys.readouterr().out.splitlines()
    label = "billing_contact_details" + (" [aggregate]" if show_aggregates else "")
    width = len(label)
    header = next(line for line in lines if line.startswith("Field "))
    aggregate_row = next(line for line in lines if line.startswith(label))
    leaf_row = next(line for line in lines if line.startswith("reference "))
    assert header.startswith(f"{'Field':<{width}} {'TP':>6}")
    assert aggregate_row.startswith(f"{label:<{width}} {1:>6}")
    assert leaf_row.startswith(f"{'reference':<{width}} {1:>6}")
