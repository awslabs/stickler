"""The typed half of `ProcessEvaluation`: it agrees with the dicts beside it.

Regenerate the schema snapshot after an intended change:
    python tests/structured_object_evaluator/test_typed_bulk_result.py
"""

import gc
import json
import re
import subprocess
import sys
import weakref
from pathlib import Path
from typing import List, Optional

import numpy as np
import pytest

import stickler
from stickler import (
    BulkStructuredModelEvaluator,
    ComparableField,
    EvalResult,
    StructuredModel,
    aggregate_from_comparisons,
)
from stickler.results import DocumentSummary, FieldMetrics
from stickler.structured_object_evaluator.models.post_comparison_accumulator import (
    DocumentRejected,
)
from stickler.structured_object_evaluator.utils.pretty_print import print_non_matches
from stickler.utils.process_evaluation import ProcessEvaluation

DOCS = Path(__file__).resolve().parents[2] / "docs/docs"
SCHEMA = DOCS / "API-Reference/process-evaluation.schema.json"


class Address(StructuredModel):
    street: str = ComparableField(threshold=0.8)
    city: str = ComparableField(threshold=0.9)


class Item(StructuredModel):
    sku: str = ComparableField(threshold=0.9)
    origin: Optional[Address] = ComparableField(default=None)


class Invoice(StructuredModel):
    vendor: str = ComparableField(weight=3.0, threshold=0.8)
    billing: Optional[Address] = ComparableField(default=None)
    items: List[Item] = ComparableField(default_factory=list)


def invoice(vendor="Acme", city="Boston", skus=("A1", "B2")):
    return Invoice(
        vendor=vendor,
        billing=Address(street="12 Main Street", city=city) if city else None,
        items=[Item(sku=sku) for sku in skus],
    )


PAIRS = [
    ("good", invoice(), invoice()),
    ("city", invoice(), invoice(city="Denver", skus=("A1",))),
    ("bad", invoice(), invoice(vendor="Umbrella", city=None, skus=("Z9", "B2", "C3"))),
]


def run(pairs=PAIRS, **kwargs):
    evaluator = BulkStructuredModelEvaluator(
        target_schema=Invoice, keep_documents=True, **kwargs
    )
    for doc_id, gt, pred in pairs:
        evaluator.update(gt, pred, doc_id=doc_id)
    return evaluator


def schema_text() -> str:
    schema = ProcessEvaluation.model_json_schema(mode="serialization")
    return json.dumps(schema, indent=2) + "\n"


# --- agreement with the dicts ------------------------------------------------


def assert_same(typed, entry):
    for key in ("tp", "fp", "fd", "fa", "fn", "tn"):
        assert getattr(typed.overall, key) == entry.get(key, 0), key
    for rate in ("precision", "recall", "f1", "accuracy"):
        assert getattr(typed, rate) == entry[f"cm_{rate}"], rate


def test_typed_numbers_equal_the_dicts():
    result = run().compute()
    assert result.overall.fp and result.overall.fn  # the data exercises both
    assert_same(result, result.metrics)
    assert result.weighted_overall_score == result.metrics["weighted_overall_score"]
    assert set(result.field_metrics) <= set(result.fields)
    for path, entry in result.field_metrics.items():
        assert_same(result[path], entry)
        assert result[path].mean_score == entry.get("mean_score")


def test_update_returns_what_evaluate_returns():
    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
    for doc_id, gt, pred in PAIRS:
        ours = evaluator.update(gt, pred, doc_id=doc_id)
        theirs = stickler.evaluate(gt, pred, doc_id=doc_id)
        assert isinstance(ours, EvalResult)
        assert ours.model_dump() == theirs.model_dump()
        assert ours.non_matches == theirs.non_matches
        assert "field_comparisons" not in ours.raw


# --- fixed shape -------------------------------------------------------------


def test_every_declared_path_is_present_without_data():
    empty = BulkStructuredModelEvaluator(target_schema=Invoice).compute()
    assert list(empty.fields) == [
        "vendor",
        "billing",
        "billing.street",
        "billing.city",
        "items",
        "items.sku",
        "items.origin",
        "items.origin.street",
        "items.origin.city",
    ]
    assert empty["billing.city"] == FieldMetrics(path="billing.city")
    assert list(run().compute().fields) == list(empty.fields)


def test_without_a_schema_fields_are_the_paths_in_the_data():
    raws = [g.compare_with(p, include_confusion_matrix=True) for _, g, p in PAIRS]
    result = aggregate_from_comparisons(raws)
    assert set(result.fields) == set(result.field_metrics)
    assert result.overall == run().compute().overall
    assert result.documents is None


def test_lookup_suggests_the_closest_path():
    result = run().compute()
    assert "billing.city" in result
    with pytest.raises(KeyError, match="Did you mean 'billing.city'"):
        result["billing.cty"]


# --- documents ---------------------------------------------------------------


def test_documents_match_each_document():
    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice, keep_documents=True)
    results = [evaluator.update(gt, pred, doc_id=i) for i, gt, pred in PAIRS]
    documents = evaluator.compute().documents
    assert documents == [
        DocumentSummary(
            doc_id=r.doc_id,
            overall_score=r.overall_score,
            matched=r.matched,
            overall=r.overall,
        )
        for r in results
    ]
    assert {d.matched for d in documents} == {True, False}


def test_document_verdict_uses_the_schemas_match_threshold():
    class Strict(StructuredModel):
        match_threshold = 0.95
        name: str = ComparableField(threshold=0.5)

    evaluator = BulkStructuredModelEvaluator(target_schema=Strict, keep_documents=True)
    evaluator.update(Strict(name="banana"), Strict(name="banane"), doc_id="near")
    evaluator.update(Strict(name="banana"), Strict(name="banana"), doc_id="same")
    near, same = evaluator.compute().documents
    assert 0.5 < near.overall_score < 0.95
    assert (near.matched, same.matched) == (False, True)


def test_reset_clears_the_documents():
    evaluator = run()
    evaluator.reset()
    assert evaluator.compute().documents == []
    evaluator.update(*PAIRS[0][1:], doc_id="again")
    assert [d.doc_id for d in evaluator.compute().documents] == ["again"]


def test_save_metrics_writes_the_documents(tmp_path):
    evaluator = run()
    path = tmp_path / "metrics.json"
    evaluator.save_metrics(str(path))
    saved = json.loads(path.read_text())["documents"]
    assert [d["doc_id"] for d in saved] == ["good", "city", "bad"]
    assert [d["overall_score"] for d in saved] == [
        d.overall_score for d in evaluator.compute().documents
    ]


def test_saved_totals_keep_the_version_that_scored_them(tmp_path, monkeypatch):
    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
    document = evaluator.update(invoice(), invoice())
    result = evaluator.compute()
    assert document.stickler_version == result.stickler_version == stickler.__version__

    path = tmp_path / "metrics.json"
    evaluator.save_metrics(str(path))
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
    assert metadata["stickler_version"] == stickler.__version__

    saved = result.model_dump_json()
    monkeypatch.setattr(stickler, "__version__", "99.0.0")
    assert ProcessEvaluation.model_validate_json(saved).stickler_version != "99.0.0"

    unlabelled = json.loads(saved)
    del unlabelled["stickler_version"]
    assert ProcessEvaluation.model_validate(unlabelled).stickler_version is None


def _scored_with(monkeypatch, version):
    monkeypatch.setattr(stickler, "__version__", version)
    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
    evaluator.update(invoice(), invoice())
    return evaluator


def test_a_state_keeps_the_version_that_scored_it(monkeypatch):
    old = _scored_with(monkeypatch, "1.0.0").get_state()
    new = _scored_with(monkeypatch, "2.0.0").get_state()

    def version(*states, then_update=False):
        evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
        evaluator.load_state(states[0])
        for state in states[1:]:
            evaluator.merge_state(state)
        if then_update:
            evaluator.update(invoice(), invoice())
        return evaluator.compute().stickler_version

    assert version(old) == version(old, old) == "1.0.0"
    assert version(old, new) is version(new, old) is None
    assert version(old, then_update=True) is None
    assert version(new, then_update=True) == "2.0.0"

    unlabelled = {k: v for k, v in new.items() if k != "stickler_version"}
    assert version(unlabelled) is version(new, unlabelled) is None

    empty = BulkStructuredModelEvaluator(target_schema=Invoice).get_state()
    assert version(empty, old) == version(old, empty) == "1.0.0"


def test_totals_of_saved_comparisons_name_no_version(tmp_path):
    comparison = invoice().compare_with(invoice(), include_confusion_matrix=True)
    assert stickler.aggregate_from_comparisons([comparison]).stickler_version is None

    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
    evaluator.update(invoice(), invoice())
    evaluator.update_from_comparison_result(comparison)
    assert evaluator.compute().stickler_version is None
    evaluator.save_metrics(str(tmp_path / "m.json"))
    saved = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert saved["metadata"]["stickler_version"] is None

    evaluator.reset()
    assert evaluator.compute().stickler_version == stickler.__version__


@pytest.mark.parametrize("model", [ProcessEvaluation, stickler.EvalResult])
def test_an_unknown_schema_version_raises_on_load(model):
    fields = {"overall_score": 1.0, "match_threshold": 0.7, "matched": True}
    assert model.model_validate({**fields, "schema_version": 1})
    with pytest.raises(ValueError, match="schema_version"):
        model.model_validate({**fields, "schema_version": 2})


def test_documents_are_none_unless_requested():
    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice)
    evaluator.update(invoice(), invoice())
    assert evaluator.compute().documents is None
    assert evaluator.get_state()["documents"] is None


@pytest.mark.parametrize(
    "given, kept",
    [("a", "a"), (7, 7), (np.int64(7), 7), (float("nan"), "nan"), (None, "doc_0")],
)
def test_doc_ids_from_a_dataframe(given, kept):
    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice, keep_documents=True)
    assert evaluator.update(invoice(), invoice(), doc_id=given).doc_id == kept
    [document] = evaluator.compute().documents
    assert document.doc_id == kept and type(document.doc_id) is type(kept)


def test_a_document_that_raises_or_is_rejected_returns_none(monkeypatch):
    evaluator = BulkStructuredModelEvaluator(target_schema=Invoice, keep_documents=True)
    accumulator = evaluator._accumulators[0]

    def reject(doc_id):
        if doc_id == "repeat":
            raise DocumentRejected("repeat")

    monkeypatch.setattr(accumulator, "start_document", reject)
    assert evaluator.update(None, invoice(), doc_id="broken") is None
    assert evaluator.update(invoice(), invoice(), doc_id="repeat") is None
    assert evaluator.update(invoice(), invoice(), doc_id="fine") is not None
    result = evaluator.compute()
    assert [d.doc_id for d in result.documents] == ["fine"]
    assert [e["doc_id"] for e in result.errors] == ["broken", "repeat"]
    assert result.overall.fn == 1  # the document that raised


# --- state -------------------------------------------------------------------


@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("flip", [False, True])
def test_uneven_merge_equals_a_single_run(split, flip):
    shards = [PAIRS[:split], PAIRS[split:]]
    if flip:
        shards.reverse()
    # Through JSON, as a checkpoint is saved.
    states = [json.loads(json.dumps(run(shard).get_state())) for shard in shards]
    merged = BulkStructuredModelEvaluator(target_schema=Invoice, keep_documents=True)
    merged.load_state(states[0])
    merged.merge_state(states[1])
    merged, single = merged.compute(), run().compute()

    assert merged.overall == single.overall
    assert merged.weighted_overall_score == pytest.approx(single.weighted_overall_score)
    for path, field in single.fields.items():
        assert merged[path].overall == field.overall
        assert merged[path].mean_score == pytest.approx(field.mean_score)
    by_id = {d.doc_id: d for d in merged.documents}
    assert by_id == {d.doc_id: d for d in single.documents}


@pytest.mark.parametrize("method", ["load_state", "merge_state"])
def test_state_without_documents_is_refused_when_they_were_requested(method):
    plain = BulkStructuredModelEvaluator(target_schema=Invoice)
    state = plain.get_state()
    getattr(run(), method)(state)  # nothing processed, so nothing is missing
    plain.update(invoice(), invoice())
    state = plain.get_state()
    del state["documents"]  # as in a checkpoint from an earlier version
    keeper = run()
    before = keeper.get_state()
    with pytest.raises(ValueError, match="keep_documents=True"):
        getattr(keeper, method)(state)
    assert keeper.get_state() == before
    getattr(plain, method)(run().get_state())  # the other way round is fine


def test_non_matches_through_state_are_none_not_empty(capsys):
    single = run().compute()
    assert len(single.non_matches) > 0  # the rows a merge would lose
    state = json.loads(json.dumps(run(PAIRS[:2]).get_state()))
    assert "non_matches" not in state  # the state stays independent of the rows

    reloaded = run([])
    reloaded.load_state(state)
    reloaded.update(*PAIRS[2][1:], doc_id="bad")  # a later row would look complete
    after = reloaded.compute()
    assert after.non_matches is None
    assert after.errors == [] and after.document_count == 3  # the update still counts
    print_non_matches(after, use_color=False)
    assert "merge_state() do not carry them." in capsys.readouterr().out

    merged = run()
    merged.merge_state(json.loads(json.dumps(run(PAIRS[2:]).get_state())))
    assert merged.compute().non_matches is None
    merged.update(*PAIRS[2][1:], doc_id="bad2")
    assert merged.compute().errors == []  # the update after a merge still counts

    merged.reset()
    merged.update(*PAIRS[2][1:], doc_id="bad")
    assert len(merged.compute().non_matches) > 0


@pytest.mark.parametrize("method", ["load_state", "merge_state"])
def test_a_state_whose_only_document_raised_loses_the_non_matches(method):
    """An earlier release could save such a state after adding the rows."""
    peer = run([])
    row = {"field_path": "vendor", "non_match_type": "FD"}
    peer.update_from_comparison_result(
        {"confusion_matrix": None, "non_matches": [row]}, doc_id="broken"
    )
    state = peer.get_state()
    assert state["processed_count"] == 0 and len(state["errors"]) == 1
    assert peer.compute().non_matches == []  # a document that raised adds no row

    evaluator = run()
    getattr(evaluator, method)(json.loads(json.dumps(state)))
    assert evaluator.compute().non_matches is None


def test_an_empty_state_keeps_the_non_matches():
    evaluator = run()
    rows = evaluator.compute().non_matches
    evaluator.merge_state(run([]).get_state())
    assert evaluator.compute().non_matches == rows


def test_loading_an_empty_state_clears_the_non_matches():
    evaluator = run()
    assert len(evaluator.compute().non_matches) > 0
    evaluator.load_state(run([]).get_state())  # replaces, so the old rows go
    assert evaluator.compute().non_matches == []


# --- built from dicts, saved and loaded --------------------------------------


def test_a_result_built_from_the_dicts_alone_is_typed():
    result = ProcessEvaluation(
        metrics={"tp": 3, "fp": 1, "fn": 0, "weighted_overall_score": 0.8},
        field_metrics={"total": {"tp": 1, "fp": 2, "fd": 1, "fa": 1, "mean_score": 0.5}},
    )
    assert result.precision == 0.75  # an unsplit fp still counts
    assert result.weighted_overall_score == 0.8
    assert result["total"].overall.fa == 1
    assert result["total"].mean_score == 0.5
    assert ProcessEvaluation().overall.tp == 0


def test_json_round_trip():
    result = run().compute()
    saved = result.model_dump_json()
    loaded = ProcessEvaluation.model_validate_json(saved)
    assert loaded.model_dump(mode="json") == result.model_dump(mode="json")
    # The rates are saved, so a reader without stickler need not recompute them.
    sku = json.loads(saved)["fields"]["items.sku"]
    assert sku["overall"]["f1"] == result["items.sku"].f1
    assert "f1" not in sku  # once per row, in its counts
    assert loaded.f1 == result.f1
    assert loaded["items.sku"] == result["items.sku"]


def _without_rates(node):
    if isinstance(node, dict):
        rates = {"precision", "recall", "f1", "accuracy"}
        return {k: _without_rates(v) for k, v in node.items() if k not in rates}
    if isinstance(node, list):
        return [_without_rates(v) for v in node]
    return node


@pytest.mark.parametrize("edit", ["remove the rates", "tamper with one f1"])
def test_loading_recomputes_the_rates(edit):
    result = run().compute()
    saved = json.loads(result.model_dump_json())
    if edit == "remove the rates":
        saved = _without_rates(saved)
    else:
        saved["fields"]["items.sku"]["overall"]["f1"] = 0.123
        saved["overall"]["f1"] = 0.123
        assert 0.123 not in (result["items.sku"].f1, result.f1)
    loaded = ProcessEvaluation.model_validate_json(json.dumps(saved))
    assert loaded["items.sku"].f1 == result["items.sku"].f1
    assert loaded.f1 == result.f1
    assert loaded.model_dump(mode="json") == result.model_dump(mode="json")


def test_schema_snapshot():
    assert SCHEMA.read_text(encoding="utf-8") == schema_text(), (
        "The public result shape changed. If intended, run "
        "`python tests/structured_object_evaluator/test_typed_bulk_result.py` "
        "and review the diff."
    )


@pytest.mark.parametrize("model", [ProcessEvaluation, FieldMetrics, DocumentSummary])
def test_every_field_is_documented(model):
    assert [n for n, f in model.model_fields.items() if not f.description] == []


# --- report ------------------------------------------------------------------


def test_report_lists_the_worst_documents_first():
    text = str(run().compute())
    assert text.startswith("ProcessEvaluation: 3 documents\n")
    assert text.index("    bad ") < text.index("    city")
    assert "good" not in text  # nothing to look at


def test_report_columns_stay_aligned_with_large_counts():
    result = ProcessEvaluation(
        metrics={"tp": 1}, field_metrics={"a": {"tp": 123456}, "b": {"tp": 1}}
    )
    table = str(result).splitlines()[-3:]
    assert len({len(line) for line in table}) == 1


def test_bulk_guide_examples_print_what_the_guide_shows(tmp_path):
    page = (DOCS / "Guides/Evaluation/bulk-evaluation.md").read_text(encoding="utf-8")
    setup = re.search(r"## Basic Setup.*?```python\n(.*?)```", page, re.S)[1]
    [(code, shown)] = re.findall(
        r"```python\n((?:(?!```).)*)```\n\n```text\n(ProcessEvaluation.*?)\n```",
        page,
        re.S,
    )
    done = subprocess.run(
        [sys.executable, "-c", setup + code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.stdout.rstrip() == shown, done.stderr


# --- follow-ups --------------------------------------------------------------


def test_specs_cache_uses_weak_keys_and_clears_on_reset():
    def _update_with_dynamic_schema(ev: BulkStructuredModelEvaluator):
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        dyn_cls = StructuredModel.from_json_schema(schema)
        ev.update(dyn_cls(name="a"), dyn_cls(name="a"))
        return weakref.ref(dyn_cls)

    evaluator = BulkStructuredModelEvaluator(target_schema=None)
    ref = _update_with_dynamic_schema(evaluator)
    assert len(evaluator._specs) == 1

    evaluator.reset()
    assert len(evaluator._specs) == 0

    ref = _update_with_dynamic_schema(evaluator)
    assert len(evaluator._specs) == 1
    gc.collect()
    assert ref() is None
    assert len(evaluator._specs) == 0


def test_bulk_evaluator_pickles_through_joblib_workers():
    from joblib import Parallel, delayed

    class LineItem(StructuredModel):
        description: Optional[str] = None

    class Invoice(StructuredModel):
        total: Optional[str] = None
        line_items: Optional[List[LineItem]] = None

    def score(ev, chunk):
        for doc_id, (g, p) in chunk:
            ev.update(Invoice(total=g), Invoice(total=p), doc_id=doc_id)
        return ev.get_state()

    chunks = [[("d1", ("10", "10"))], [("d2", ("20", "99"))]]
    ev = BulkStructuredModelEvaluator(target_schema=Invoice)
    for state in Parallel(n_jobs=2)(delayed(score)(ev, chunk) for chunk in chunks):
        ev.merge_state(state)

    result = ev.compute()
    assert result.document_count == 2
    assert result.overall.tp == 1
    assert result.overall.fd == 1


def test_process_evaluation_model_copy_preserves_declared_empty_schema_paths():
    class LineItem(StructuredModel):
        description: Optional[str] = None

    class Invoice(StructuredModel):
        total: Optional[str] = None
        line_items: Optional[List[LineItem]] = None

    ev = BulkStructuredModelEvaluator(target_schema=Invoice)
    ev.update(Invoice(total="10"), Invoice(total="10"))
    result = ev.compute()

    same = result.model_copy(update={"field_metrics": result.field_metrics})
    assert list(same.fields) == list(result.fields)
    assert same["line_items.description"].overall.tp == 0
    assert same["line_items.description"].overall.fp == 0
    assert same["line_items.description"].overall.fn == 0

    dropped = result.model_copy(update={"field_metrics": {}})
    assert list(dropped.fields) == list(result.fields)
    assert dropped["total"].overall.tp == 0
    assert dropped["line_items.description"].overall.tp == 0


def test_process_evaluation_model_copy_syncs_typed_view():
    base = ProcessEvaluation(
        metrics={"tp": 1, "fp": 0, "fn": 0, "weighted_overall_score": 0.5},
        field_metrics={"total": {"tp": 1, "fp": 0, "fn": 0, "mean_score": 0.5}},
    )
    updated_metrics = base.model_copy(
        update={"metrics": {"tp": 4, "fp": 1, "fn": 0, "weighted_overall_score": 0.9}}
    )
    assert updated_metrics.overall.tp == 4
    assert updated_metrics.precision == 0.8
    assert updated_metrics.weighted_overall_score == 0.9

    reset_score = base.model_copy(update={"metrics": {"tp": 2}})
    assert reset_score.overall.tp == 2
    assert reset_score.weighted_overall_score == 0.0

    updated_fields = base.model_copy(
        update={"field_metrics": {"total": {"tp": 2, "fp": 0, "fn": 1, "mean_score": 0.75}}}
    )
    assert updated_fields["total"].overall.tp == 2
    assert updated_fields["total"].overall.fn == 1
    assert updated_fields["total"].mean_score == 0.75

    explicit = base.model_copy(
        update={
            "metrics": {"tp": 9, "weighted_overall_score": 0.2},
            "weighted_overall_score": 0.99,
            "field_metrics": {"a": {"tp": 1}},
            "fields": {},
        }
    )
    assert explicit.overall.tp == 9
    assert explicit.weighted_overall_score == 0.99
    assert explicit.fields == {}

    unrelated = base.model_copy(update={"document_count": 99})
    assert unrelated.fields == base.fields
    assert unrelated.overall == base.overall
    assert unrelated.document_count == 99


@pytest.mark.parametrize("method", ["load_state", "merge_state"])
@pytest.mark.parametrize(
    "bad_documents",
    [
        "not-a-list",
        {"doc": 1},
        [["d1", 0.5]],
        ["12345678"],
        [[None, 1.0, True, 1, 0, 0, 0, 0]],
        [["d1", float("nan"), True, 1, 0, 0, 0, 0]],
        [["d1", 1.0, "yes", 1, 0, 0, 0, 0]],
        [["d1", 1.0, True, -1, 0, 0, 0, 0]],
        [["d1", 1.0, True, "1", 0, 0, 0, 0]],
    ],
)
def test_malformed_documents_rejected_eagerly(method, bad_documents):
    keeper = run()
    before = keeper.get_state()
    incoming = run(PAIRS[:1]).get_state()
    incoming["documents"] = bad_documents
    with pytest.raises(ValueError):
        getattr(keeper, method)(incoming)
    assert keeper.get_state() == before


def test_evaluation_readme_example_runs(tmp_path):
    page = (DOCS / "Guides/Evaluation/README.md").read_text(encoding="utf-8")
    model = re.search(r"### Example Model.*?```python\n(.*?)```", page, re.S)[1]
    run_block = re.search(r"## Run the Evaluation.*?```python\n(.*?)```", page, re.S)[1]
    done = subprocess.run(
        [sys.executable, "-c", model + "\n" + run_block],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert "EvalResult: matched" in done.stdout
    assert "customer_name Acme Corporation Acme Corp" in done.stdout


if __name__ == "__main__":
    SCHEMA.write_text(schema_text(), encoding="utf-8")
