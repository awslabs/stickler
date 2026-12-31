"""The two confusion-matrix rollup nodes answer two different questions.

`confusion_matrix.overall` classifies a node's direct children. On a list field
those children are the item pairings, so it reads as an object verdict: was this
pairing genuine, or spurious. At the root they are the root's own fields, so the
two units can mix in one count, which `TestTheRootMixesHeaderLeavesWithItemPairings`
pins. `confusion_matrix.aggregate` counts every
value in the document once.

`match_threshold` decides which list items are compared field by field. The values
of an item below it all count as wrong, because it is treated as a different item,
so any that agree do so by chance. A caller who wants them compared lowers
`match_threshold`, which `test_lowering_match_threshold_compares_the_fields` pins.
`test_aggregate_counts_every_value.py` pins the counting rule itself.

These tests pin the numbers and the snippet the documentation publishes, so
neither can go stale:

    docs/docs/Guides/Evaluation/understanding-results.md#overall-vs-aggregate
    docs/docs/Advanced/threshold-gated-evaluation.md
"""

import re
from pathlib import Path
from typing import List, Optional

import pytest

from stickler import BulkStructuredModelEvaluator
from stickler.comparators.exact import ExactComparator
from stickler.structured_object_evaluator.models.comparable_field import (
    ComparableField,
)
from stickler.structured_object_evaluator.models.structured_model import (
    StructuredModel,
)

FIELDS = ("sku", "desc", "qty", "unit", "tax", "total")


class Line(StructuredModel):
    """Six exact-match leaves, so every leaf comparison is unambiguous."""

    match_threshold = 0.7

    sku: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    desc: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    qty: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    unit: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    tax: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    total: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )


class Invoice(StructuredModel):
    lines: List[Line] = []


def _line(index: int, *, wrong: bool = False) -> Line:
    values = {name: f"{name}{index}" for name in FIELDS}
    if wrong:
        values["total"] = "WRONG"
    return Line(**values)


def _line_type(match_threshold: float) -> type:
    """A six-leaf line-item model with the given `match_threshold`."""
    return type(
        "Line",
        (StructuredModel,),
        {
            "__annotations__": {name: Optional[str] for name in FIELDS},
            "match_threshold": match_threshold,
            **{
                name: ComparableField(
                    comparator=ExactComparator(), threshold=1.0, default=None
                )
                for name in FIELDS
            },
        },
    )


def _doc_type(line_type: type) -> type:
    """A document holding a list of the given line-item model."""
    return type(
        "Doc",
        (StructuredModel,),
        {"__annotations__": {"lines": List[line_type]}, "lines": []},
    )


_PAGES_PUBLISHING_THE_CLEAN_CHECK = (
    "docs/docs/Guides/Evaluation/understanding-results.md",
    # Correct today, and nothing was stopping it drifting: the page walk named
    # only the doc page and the repo walk covers `*.py` plus
    # `docs/**/*.md`, so the release note the snippet ships in was unguarded.
    "CHANGELOG.md",
)

# Third-party code is not ours to lint, and a contributor's environment is not
# always `.venv`. Restricting the walk to the trees we author is both the fix for
# that and a large speed-up over globbing the repo.
_TREES_WE_AUTHOR = ("src", "tests", "docs", "examples")

# `overall` and `fa` in ONE subscript chain, in either quoting style, with an
# optional node variable in front (`cm['overall']['fa']`, `overall["fa"]`).
# Deliberately not "both words appear in the block": reading `fa` off `aggregate`
# alongside `fp` off `overall` is correct and must not be flagged.
_READS_FA_OFF_OVERALL = re.compile(
    r"""\[\s*['"]overall['"]\s*\]\s*\[\s*['"]fa['"]\s*\]"""
    r"""|\boverall\s*\[\s*['"]fa['"]\s*\]"""
)


def _authored_prose(repo_root: Path):
    """Every line this repo authors about the rollup nodes: (path, lineno, text).

    `src/**/*.py`, `docs/**/*.md` and `README.md` are the surfaces a reader sees, and
    `tests/**/*.py` because a worked example in a test is the next person's copy
    source. `CHANGELOG.md` is included too, but only its NEWEST notes: older shipped
    release notes record what was said at the time and are not rewritten, while the
    newest section is authored by the same change as the docs and drifted from them
    twice. "Newest" is the first heading through the end of the first section with
    content, not the literal `## [Unreleased]`, which a release empties. The walk
    this replaces never reached the changelog at all, and carried an
    `exempt = {Path("CHANGELOG.md")}` that therefore could not fire -- dead code
    reading as a deliberate exemption.

    This file is skipped of necessity: the guards below spell the banned phrases out.
    """
    for path in (
        sorted(repo_root.glob("src/**/*.py"))
        + sorted(repo_root.glob("docs/**/*.md"))
        + sorted(repo_root.glob("tests/**/*.py"))
        + [repo_root / "README.md"]
    ):
        if path == Path(__file__).resolve() or ".venv" in path.parts:
            continue
        relative = path.relative_to(repo_root)
        for number, line in enumerate(
            path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
        ):
            yield relative, number, line

    lines = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("## [")]
    assert starts, "CHANGELOG.md has no `## [...]` heading to scan"
    # The NEWEST notes: `## [Unreleased]` between releases, and the just-cut version
    # immediately after one. Keyed on "first section with content" rather than on the
    # literal `[Unreleased]`, because cutting a release empties that heading and moves
    # the notes under a version number, which broke every guard here the moment 1.0
    # was cut. Older shipped sections stay out, which is the original point.
    window_end = None
    for index, start in enumerate(starts):
        section_end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        if any(lines[j].strip() for j in range(start + 1, section_end)):
            window_end = section_end
            break
    # Asserted, not defaulted. `window_end = len(lines)` as a fallback would scan
    # every shipped release note -- the exact inverse of the intent above -- and do
    # it silently. The paired test derives the window the same way and asserts here
    # too, so a default would also make the two disagree in precisely the case this
    # pair exists to keep in agreement.
    assert window_end is not None, (
        "every `## [...]` section in CHANGELOG.md is empty, so there are no newest "
        "notes to scan"
    )
    for number in range(starts[0], window_end):
        yield Path("CHANGELOG.md"), number + 1, lines[number]


def _phrase_hits(repo_root: Path, banned) -> list:
    """Every authored line containing a banned phrase, wraps included.

    Matching per line let a phrase hide in a hard wrap. `CHANGELOG.md` is wrapped
    at ~80 columns, and a banned phrase was already split across two lines there,
    so the guards below passed while the claim was present. This joins each file's
    authored lines, collapses runs of whitespace, and reports the line the match
    STARTS on, so a wrapped phrase is caught and still located.
    """
    per_file = {}
    for path, number, line in _authored_prose(repo_root):
        per_file.setdefault(path, []).append((number, line))

    offenders = []
    for path, numbered in per_file.items():
        # Character offset -> source line, so a hit can be attributed.
        joined_parts, starts = [], []
        cursor = 0
        for number, line in numbered:
            text = line.strip()
            starts.append((cursor, number))
            joined_parts.append(text)
            cursor += len(text) + 1
        joined = " ".join(joined_parts).lower()
        joined = re.sub(r"\s+", " ", joined)
        for phrase in banned:
            start = joined.find(phrase)
            while start != -1:
                number = next(
                    (n for off, n in reversed(starts) if off <= start), numbered[0][0]
                )
                offenders.append(f"{path}:{number}")
                start = joined.find(phrase, start + 1)
    return sorted(set(offenders))


def _documented_clean_check(cm: dict) -> bool:
    """The "did anything fail" check the doc pages publish, verbatim.

    Defined once so the pages and the tests cannot drift apart. It sums `fp`
    rather than `fa + fd` because `FP = FA + FD` by construction, so the two are
    equivalent today and `fp` cannot go stale if a class is ever added.

    Both nodes are read because each is blind to the other's failures: an object
    can fail as a whole while each of its fields passes, which only `overall`
    shows, while a value invented on a null leaf is `fa` under `aggregate` and
    leaves `overall` untouched.

    Published in:

        docs/docs/Guides/Evaluation/understanding-results.md#asking-whether-anything-failed
    """
    return (
        cm["aggregate"]["fp"] + cm["aggregate"]["fn"] == 0
        and cm["overall"]["fp"] + cm["overall"]["fn"] == 0
    )


@pytest.fixture
def one_bad_leaf_of_thirty():
    """Five line items of six leaves each; one leaf of one item is wrong.

    Every item still pairs above `match_threshold`, which is the whole point:
    the failure is invisible to anything counting pairings.
    """
    ground_truth = Invoice(lines=[_line(i) for i in range(5)])
    prediction = Invoice(lines=[_line(i, wrong=(i == 2)) for i in range(5)])
    return ground_truth.compare_with(
        prediction, include_confusion_matrix=True, add_derived_metrics=True
    )


class TestRejectedItemsEarnNoCredit:
    """The values of a list item below `match_threshold` all count as wrong.

    It is treated as a different item, so values that agree do so by chance.
    `match_threshold` is therefore the knob for comparing its fields.
    """

    def test_every_value_is_counted_whether_or_not_the_item_matched(self):
        good = {name: f"{name}0" for name in FIELDS}
        ground_truth = Invoice(lines=[Line(**good), Line(**good)])

        rows = []
        for n_wrong in range(4):
            bad = {**good}
            for name in list(FIELDS)[:n_wrong]:
                bad[name] = "WRONG"
            cm = ground_truth.compare_with(
                Invoice(lines=[Line(**good), Line(**bad)]),
                include_confusion_matrix=True,
                add_derived_metrics=True,
            )["confusion_matrix"]
            aggregate = cm["aggregate"]
            rows.append((n_wrong, aggregate["tp"], aggregate["fd"]))

        # 12 values exist in every case. The second item drops below
        # match_threshold (0.7) at 2 of 6 wrong, from which point none of its
        # values earns credit.
        assert rows == [(0, 12, 0), (1, 11, 1), (2, 6, 6), (3, 6, 6)]

    def test_a_rejected_item_is_one_object_and_six_values(self):
        good = {name: f"{name}0" for name in FIELDS}
        bad = {**good, "sku": "WRONG", "desc": "WRONG"}  # 4/6 = 0.6667

        cm = Invoice(lines=[Line(**good)]).compare_with(
            Invoice(lines=[Line(**bad)]),
            include_confusion_matrix=True,
            add_derived_metrics=True,
        )["confusion_matrix"]

        assert cm["aggregate"]["fd"] == 6
        assert cm["aggregate"]["tp"] == 0
        assert cm["overall"]["fd"] == 1

    def test_lowering_match_threshold_compares_the_fields(self):
        """The documented remedy: let the item match, and its fields are compared."""
        good = {name: f"{name}0" for name in FIELDS}
        bad = {**good, "sku": "WRONG", "desc": "WRONG"}  # scores 4/6 = 0.6667

        def counts(match_threshold):
            line_type = _line_type(match_threshold)
            doc_type = _doc_type(line_type)
            cm = doc_type(lines=[line_type(**good)]).compare_with(
                doc_type(lines=[line_type(**bad)]),
                include_confusion_matrix=True,
                add_derived_metrics=True,
            )["confusion_matrix"]
            return cm["aggregate"]["tp"], cm["aggregate"]["fd"]

        # Above the item's score: rejected, so none of its values is right.
        assert counts(0.70) == (0, 6)

        # Below it: matched, so only the two bad values are wrong.
        assert counts(0.66) == (4, 2)

    def test_lowering_match_threshold_beside_matched_items(self):

        def counts(match_threshold, items, bad_index):
            line_type = _line_type(match_threshold)
            doc_type = _doc_type(line_type)
            good = {name: f"{name}0" for name in FIELDS}
            bad = {**good, "sku": "WRONG", "desc": "WRONG"}  # 4/6 = 0.6667
            cm = doc_type(lines=[line_type(**good) for _ in range(items)]).compare_with(
                doc_type(
                    lines=[
                        line_type(**(bad if i == bad_index else good))
                        for i in range(items)
                    ]
                ),
                include_confusion_matrix=True,
                add_derived_metrics=True,
            )["confusion_matrix"]
            return (
                cm["overall"]["tp"],
                cm["overall"]["fd"],
                cm["aggregate"]["tp"],
                cm["aggregate"]["fd"],
            )

        # Two items, the second at 4/6.
        assert counts(0.70, items=2, bad_index=1) == (1, 1, 6, 6)
        assert counts(0.66, items=2, bad_index=1) == (2, 0, 10, 2)

        # Five items, the third at 4/6.
        assert counts(0.70, items=5, bad_index=2) == (4, 1, 24, 6)
        assert counts(0.66, items=5, bad_index=2) == (5, 0, 28, 2)


class TestRollupNodesCountDifferentThings:
    def test_overall_counts_item_pairings(self, one_bad_leaf_of_thirty):
        """Five items paired, so five true positives and nothing wrong."""
        overall = one_bad_leaf_of_thirty["confusion_matrix"]["overall"]

        assert overall["tp"] == 5
        assert overall["fd"] == 0
        assert overall["fn"] == 0
        assert overall["fp"] == 0

    def test_aggregate_counts_leaf_comparisons(self, one_bad_leaf_of_thirty):
        """Thirty leaves, one of which failed."""
        aggregate = one_bad_leaf_of_thirty["confusion_matrix"]["aggregate"]

        assert aggregate["tp"] == 29
        assert aggregate["fd"] == 1
        assert aggregate["fn"] == 0
        assert aggregate["fp"] == 1  # fp == fa + fd

    def test_the_documented_derived_metrics(self, one_bad_leaf_of_thirty):
        """The exact numbers both doc pages print, side by side."""
        cm = one_bad_leaf_of_thirty["confusion_matrix"]
        overall = cm["overall"]["derived"]
        aggregate = cm["aggregate"]["derived"]

        # `overall` reports a flawless document.
        assert overall["cm_precision"] == pytest.approx(1.0)
        assert overall["cm_recall"] == pytest.approx(1.0)
        assert overall["cm_f1"] == pytest.approx(1.0)

        # `aggregate` sees the bad leaf.
        assert aggregate["cm_precision"] == pytest.approx(0.9667, abs=1e-4)
        assert aggregate["cm_recall"] == pytest.approx(1.0)
        assert aggregate["cm_f1"] == pytest.approx(0.9831, abs=1e-4)

    def test_overall_score_agrees_with_aggregate_and_not_with_overall(
        self, one_bad_leaf_of_thirty
    ):
        """The claim the docs rest on.

        `overall_score` is a weighted mean over the whole tree, so it tracks the
        leaf view. Reporting `overall.derived` precision beside `overall_score`
        puts two numbers in the same report that disagree by construction. That
        inequality is the load-bearing half.

        The equality with `aggregate` precision is narrower than it looks, and is
        not a general property. A weighted mean of leaf scores equals
        `tp / (tp + fp)` only while all four of this fixture's conditions hold:
        every leaf scores exactly 0.0 or 1.0, weights are uniform, there are no
        FN, and no subtree was rejected. Break the last one and they part
        company, which `test_a_rejected_subtree_separates_the_two_numbers`
        pins.
        """
        cm = one_bad_leaf_of_thirty["confusion_matrix"]
        score = one_bad_leaf_of_thirty["overall_score"]

        assert score == pytest.approx(0.9667, abs=1e-4)
        assert score == pytest.approx(cm["aggregate"]["derived"]["cm_precision"])
        assert score != pytest.approx(cm["overall"]["derived"]["cm_precision"])

    def test_a_rejected_subtree_separates_the_two_numbers(self):
        """The equality above is a property of the fixture, not of the engine.

        With one item of five rejected, none of its six values earns credit in
        `aggregate`, while `overall_score` keeps the item's partial score.
        """

        def rejected(index: int) -> Line:
            """Two of six leaves wrong, so 4/6, below `match_threshold`."""
            values = {name: f"{name}{index}" for name in FIELDS}
            values["total"] = "WRONG"
            values["tax"] = "WRONG"
            return Line(**values)

        ground_truth = Invoice(lines=[_line(i) for i in range(5)])
        prediction = Invoice(
            lines=[rejected(i) if i == 2 else _line(i) for i in range(5)]
        )
        result = ground_truth.compare_with(
            prediction, include_confusion_matrix=True, add_derived_metrics=True
        )
        cm = result["confusion_matrix"]

        assert result["overall_score"] == pytest.approx(0.9333, abs=1e-4)
        assert cm["aggregate"]["derived"]["cm_precision"] == pytest.approx(0.8)
        assert result["overall_score"] != pytest.approx(
            cm["aggregate"]["derived"]["cm_precision"]
        )

    def test_a_complete_failure_check_reads_both_nodes(self):
        """An object can fail as a whole while each of its fields passes."""

        class Name(StructuredModel):
            first: str = ComparableField(threshold=0.5)
            last: str = ComparableField(threshold=0.5)

        class Doc(StructuredModel):
            name: Name = ComparableField(threshold=0.9)

        cm = Doc(name=Name(first="abcd", last="abcd")).compare_with(
            Doc(name=Name(first="abcx", last="abcx")), include_confusion_matrix=True
        )["confusion_matrix"]

        assert cm["aggregate"]["fp"] + cm["aggregate"]["fn"] == 0
        assert cm["overall"]["fd"] == 1
        assert _documented_clean_check(cm) is False

    def test_the_clean_check_catches_a_value_invented_on_a_null_leaf(self):
        """The case that makes the published check read `fp`, not `fa + fd`.

        A leaf whose ground truth is null and whose prediction supplies a value
        is `fa` at that leaf, and it rolls up into `aggregate`. The item still
        pairs, so the root `overall` stays completely clean. Any check that reads
        `fa` on `overall` alone therefore reports a hallucinated value as clean,
        which is the same shape of miss as reading `overall` alone.
        """
        good = {name: f"{name}0" for name in FIELDS}
        ground_truth = Invoice(lines=[Line(**{**good, "total": None})])
        prediction = Invoice(lines=[Line(**{**good, "total": "INVENTED"})])
        cm = ground_truth.compare_with(
            prediction, include_confusion_matrix=True, add_derived_metrics=True
        )["confusion_matrix"]

        # The hallucination lands on `aggregate`, and nowhere on `overall`.
        assert cm["aggregate"]["fa"] == 1
        assert cm["aggregate"]["fp"] == 1
        assert cm["overall"]["fa"] == 0
        assert cm["overall"]["fp"] == 0

        assert _documented_clean_check(cm) is False

        # The superseded form, kept here to pin exactly why it was replaced: it
        # reads `fa` only on `overall`, where this failure never appears.
        superseded = (
            cm["aggregate"]["fd"] + cm["aggregate"]["fn"] == 0
            and cm["overall"]["fd"] + cm["overall"]["fn"] + cm["overall"]["fa"] == 0
        )
        assert superseded is True

    def test_the_nodes_converge_when_there_is_no_list(self):
        """Without a list field there are no pairings, so both count leaves.

        This is why the divergence is easy to miss: it needs a list field to
        appear at all, and the flat case gives no warning that the two nodes can
        ever disagree.
        """
        ground_truth = _line(0)
        prediction = _line(0, wrong=True)
        result = ground_truth.compare_with(
            prediction, include_confusion_matrix=True, add_derived_metrics=True
        )
        cm = result["confusion_matrix"]

        assert cm["overall"]["tp"] == cm["aggregate"]["tp"] == 5
        assert cm["overall"]["fd"] == cm["aggregate"]["fd"] == 1
        assert (
            cm["overall"]["derived"]["cm_precision"]
            == cm["aggregate"]["derived"]["cm_precision"]
        )


class TestTheDocsAndTheEngineCannotDrift:
    """The published snippet exists in four places; none may drift from this one.

    Both errors this file now guards against reached review because a number or a
    snippet was written into a page that nothing executed. `_documented_clean_check`
    is the executable copy, and this walks the pages to confirm they still match it.
    """

    def test_every_page_publishes_the_current_clean_check(self):
        repo_root = Path(__file__).resolve().parents[2]
        expected_lines = (
            "cm['aggregate']['fp'] + cm['aggregate']['fn'] == 0",
            "and cm['overall']['fp'] + cm['overall']['fn'] == 0",
        )
        superseded = "cm['overall']['fa']"

        for relative in _PAGES_PUBLISHING_THE_CLEAN_CHECK:
            page = repo_root / relative
            assert page.exists(), f"{relative} moved; update this list"
            # `CHANGELOG.md` is read through the same newest-notes window as
            # `_authored_prose`, not whole. Reading all of it forbade the retired
            # form anywhere in the file, including a future shipped note quoting it
            # as history -- which contradicts the policy that shipped notes record
            # what was said at the time and are not rewritten. It would also break
            # on archiving old releases into a separate file.
            if relative == "CHANGELOG.md":
                text = "\n".join(
                    line
                    for path, _, line in _authored_prose(repo_root)
                    if path == Path("CHANGELOG.md")
                )
                # PRESENCE is not required here, unlike the doc pages. A release
                # note publishes the snippet once and is then frozen, so the
                # snippet leaves this window as soon as any entry is added after
                # that release. Requiring it would fail on the first post-release
                # PR -- which is what happened when 1.0 was cut and the window
                # became the shipped `[1.0.0]` section.
                #
                # What must hold is the other two halves: if the newest notes DO
                # publish it, it is the current form, and they never publish the
                # retired form. Both still run below.
                publishes = "clean = (" in text
            else:
                text = page.read_text(encoding="utf-8")
                publishes = True
                assert "clean = (" in text, f"{relative} no longer publishes the check"

            if publishes:
                for line in expected_lines:
                    assert line in text, f"{relative} is missing: {line}"

            # The form that reported a hallucinated value as clean.
            assert superseded not in text, (
                f"{relative} still reads `fa` on `overall` alone, which is clean "
                f"on a value invented against a null ground-truth leaf"
            )

    def test_no_file_describes_overall_as_an_object_verdict(self):
        """`overall` classifies a node's DIRECT CHILDREN, not the node itself.

        This phrasing survived three review rounds because each round corrected the
        sites that were cited and not the claim. It is only true where the node's
        children happen to be objects: on a list field. At the root the children are
        the root's own fields, so the count mixes leaves with pairings, which
        `TestTheRootMixesHeaderLeavesWithItemPairings` pins.

        Prose is not usually worth a guard, but this one is the whole subject of the
        pages, it is published to the API reference through two docstrings, and every
        recurrence has been a fresh review finding. The fourth recurrence was in
        `CHANGELOG.md` under `## [Unreleased]`, which the walk did not reach, so
        `_authored_prose` now scans the changelog's newest notes; older shipped
        release notes stay exempt because they record what was said at the time.

        This file is exempt of necessity, since `banned` below spells the phrases
        out. That exemption is doing real work rather than being a formality: the
        module docstring says a list field's `overall` "reads as an object verdict",
        which is the one context where the phrase is accurate. Read that as the
        boundary this guard cannot police, not as an oversight.
        """
        repo_root = Path(__file__).resolve().parents[2]
        # "the unit is the object" is here because it is the form that actually
        # recurred: the phrase-based guard caught `object verdict` and friends
        # while `aggregate-metrics.md` went on saying "The unit is the object" for
        # another review round, on the page every cross-link targets. Banning the
        # concept in one spelling and not the other is how a guard passes while
        # the claim survives.
        banned = (
            "object verdict",
            "verdicts at",
            "own direct classification",
            "unit is the object",
        )
        offenders = _phrase_hits(repo_root, banned)

        assert not offenders, (
            "these describe `overall` as a verdict on the node rather than a "
            "classification of its direct children, which is false at the root "
            f"and in both docstrings published to the API reference: {offenders}"
        )

    def test_only_the_newest_changelog_notes_are_scanned(self):
        """Both directions on the scanner, because the last exemption was dead code.

        `exempt = {Path("CHANGELOG.md")}` read as a policy and was unreachable: the
        walk covered `src`, `docs` and `tests` only. So this asserts the newest notes
        really are reached, and that an older shipped release really is not.

        Derives the window the same way `_authored_prose` does rather than pinning
        the literal `## [Unreleased]`. A release empties that heading and moves the
        notes under a version number, so the literal made this test and the walker
        disagree exactly when a release was cut.
        """
        repo_root = Path(__file__).resolve().parents[2]
        scanned = {(path, number) for path, number, _ in _authored_prose(repo_root)}
        changelog = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()
        # `startswith`, matching `_authored_prose`. Exact equality meant the two
        # disagreed the moment a heading gained a suffix (`## [Unreleased] - TBD`).
        starts = [
            i for i, line in enumerate(changelog, start=1) if line.startswith("## [")
        ]
        assert starts, "CHANGELOG.md has no `## [...]` heading for either side to find"

        window_end = None
        for index, start in enumerate(starts):
            section_end = starts[index + 1] if index + 1 < len(starts) else None
            body_end = (section_end - 1) if section_end else len(changelog)
            if any(line.strip() for line in changelog[start:body_end]):
                window_end = section_end
                break
        assert window_end is not None, (
            "every `## [...]` section in CHANGELOG.md is empty, or the newest notes "
            "run to end of file, so the not-scanned half cannot be checked"
        )

        assert (Path("CHANGELOG.md"), starts[0]) in scanned
        assert (Path("CHANGELOG.md"), window_end - 1) in scanned
        assert (Path("CHANGELOG.md"), window_end) not in scanned
        assert (Path("CHANGELOG.md"), len(changelog)) not in scanned

    def test_no_file_states_the_retired_all_zero_fallback_mechanism(self):
        """`aggregate` never falls back to summing its children's `overall`."""
        repo_root = Path(__file__).resolve().parents[2]
        banned = (
            "falls back to summing",
            "recursive leaf sum",
            "leaf sum is all-zero",
            "leaf sum comes out all-zero",
            "unless every one of them is zero",
            "values are summed instead",
        )
        offenders = _phrase_hits(repo_root, banned)

        assert not offenders, (
            "these state that `aggregate` sums its children's `overall` when the "
            f"leaf sum is all-zero, which it does not do: {offenders}"
        )

    def test_no_page_reads_an_evalresult_attribute_off_a_compare_with_result(self):
        """`compare_with()` returns a `dict`; `evaluate()` returns an `EvalResult`.

        `BulkStructuredModelEvaluator.compute()` returns a `ProcessEvaluation`, which
        has some of the same attributes, so a page may read those off it.

        The `EvalResult.precision` note was written into a page whose every example
        is `compare_with()`, and told the reader that "on the first example above
        `result.precision` is 1.0". Copied, that line raises `AttributeError`.

        Scoped to the identifier `result`, which is what every page binds, and driven
        by the nearest preceding `result = ` in the file, so a page is judged on the
        binding actually in scope rather than on whether the entry point is mentioned
        somewhere nearby -- which is exactly what made the wrong line look fine.
        """
        repo_root = Path(__file__).resolve().parents[2]
        attributes = (
            "precision",
            "recall",
            "f1",
            "accuracy",
            "overall_score",
            "field_scores",
            "matched",
            "confusion_matrix",
        )
        reads = re.compile(r"(?<![\w.])result\.(" + "|".join(attributes) + r")\b")
        binds = re.compile(r"(?<![\w.])result\s*=\s*(?P<rhs>.+)")
        bulk = BulkStructuredModelEvaluator().compute()
        offenders = []

        def returns_it(rhs, attribute):
            return "evaluate(" in rhs or (
                ".compute()" in rhs and hasattr(bulk, attribute)
            )

        for page in sorted(repo_root.glob("docs/**/*.md")):
            binding = None
            for number, line in enumerate(
                page.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
            ):
                bound = binds.search(line)
                if bound:
                    binding = (number, bound.group("rhs"))
                if binding and any(
                    not returns_it(binding[1], attribute)
                    for attribute in reads.findall(line)
                ):
                    offenders.append(
                        f"{page.relative_to(repo_root)}:{number} reads an EvalResult "
                        f"attribute, but `result` was bound at :{binding[0]} by "
                        f"`{binding[1].strip()}`"
                    )

        assert not offenders, (
            "these read an `EvalResult` attribute off something that is not an "
            f"`EvalResult`, so the published line raises: {offenders}"
        )

    def test_no_file_anywhere_publishes_the_superseded_form(self):
        """The page walk above cannot see a copy that is not a page.

        One survived in `tests/auto/test_risk_surface.py`, under a comment
        calling it "the reliable question", so the form this file retires was
        still in the repo as a worked example for the next person to copy. The
        page walk missed it because it matches on the docs' quoting style and
        that copy used different variable names. This one is quoting-agnostic:
        it finds every `clean = (` in the tree and checks the block under it.

        Scoped to the trees we author rather than the whole repo. Globbing
        `**/*.py` and skipping only `.venv` failed with third-party paths for
        anyone whose environment is `venv/`, `env/` or `.tox/`, reporting them
        under a message about stickler's clean check.
        """
        repo_root = Path(__file__).resolve().parents[2]
        offenders = []

        candidates = [
            path
            for tree in _TREES_WE_AUTHOR
            for pattern in ("**/*.py", "**/*.md")
            for path in repo_root.glob(f"{tree}/{pattern}")
        ] + [repo_root / "README.md"]
        for path in sorted(set(candidates)):
            if path == Path(__file__).resolve():
                continue
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            for number, line in enumerate(lines):
                if "clean = (" not in line:
                    continue
                # Only the assignment itself. A fixed window read past the
                # closing paren, so an ordinary `assert overall["fa"] == 0`
                # written after a corrected block would fail this test, in
                # another file, for a reason unrelated to the change being
                # made. Stop when the parentheses balance.
                block_lines = []
                depth = 0
                for candidate in lines[number:]:
                    block_lines.append(candidate)
                    depth += candidate.count("(") - candidate.count(")")
                    if depth <= 0:
                        break
                block = "\n".join(block_lines)
                # The retired form reads `fa` OFF `overall`, in one subscript
                # chain: a value invented on a null ground-truth leaf is `fa` on
                # `aggregate` and leaves `overall` clean, so such a check passes
                # on a hallucination. Sum `fp` on both nodes instead.
                #
                # Matched as one chain rather than as "both words appear
                # somewhere in the block", which condemned a correct check that
                # happens to read `fa` off the OTHER node -- for example
                # `cm['overall']['fp'] == 0 and cm['aggregate']['fa'] == 0`.
                if _READS_FA_OFF_OVERALL.search(block):
                    offenders.append(f"{path.relative_to(repo_root)}:{number + 1}")

        assert not offenders, (
            "these publish a clean check reading `fa` on `overall`, which "
            f"reports clean on a hallucinated value: {offenders}"
        )


class _Contact(StructuredModel):
    """A nested object, deliberately not a list element."""

    match_threshold = 0.7

    a: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    b: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    c: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )


class TestANestedObjectIsNotThresholdGated:
    """The gating is a property of list pairing, not of objects.

    The pages said "an object below `match_threshold` is one FD and is not
    descended into" without qualification. That is true for a
    `List[StructuredModel]` item, which `StructuredListComparator` pairs and then
    accepts or rejects. A single nested `StructuredModel` field goes through
    `FieldComparator`, which has no such stage.

    Two consequences a reader with a nested-object schema needs, and neither was
    stated: the leaves are always reported, and `match_threshold` is not the knob.
    The published remedy -- "lower `match_threshold` to get leaf detail for a
    marginal object" -- was a no-op for this shape.
    """

    @staticmethod
    def _compare(field_threshold=None):
        extra = {} if field_threshold is None else {"threshold": field_threshold}

        class Doc(StructuredModel):
            contact: Optional[_Contact] = ComparableField(default=None, **extra)
            name: Optional[str] = ComparableField(
                comparator=ExactComparator(), threshold=1.0, default=None
            )

        return Doc(contact=_Contact(a="1", b="2", c="3"), name="n").compare_with(
            Doc(contact=_Contact(a="1", b="2", c="WRONG"), name="n"),
            include_confusion_matrix=True,
        )["confusion_matrix"]

    def test_the_failing_leaf_is_reported_even_when_the_object_is_rejected(self):
        """`aggregate` shows these leaves; the docs said it hid them."""
        cm = self._compare(field_threshold=0.9)
        assert (cm["overall"]["tp"], cm["overall"]["fd"]) == (1, 1)
        assert (cm["aggregate"]["tp"], cm["aggregate"]["fd"]) == (3, 1)

    def test_the_leaves_are_reported_when_it_is_accepted_too(self):
        """Same `aggregate` either way, which is the point: nothing is excluded."""
        cm = self._compare(field_threshold=0.5)
        assert (cm["overall"]["tp"], cm["overall"]["fd"]) == (2, 0)
        assert (cm["aggregate"]["tp"], cm["aggregate"]["fd"]) == (3, 1)

    def test_the_field_threshold_is_what_decides_the_verdict(self):
        boundary = {t: self._compare(field_threshold=t)["overall"] for t in (0.9, 0.5)}
        assert boundary[0.9]["fd"] == 1
        assert boundary[0.5]["fd"] == 0

    @pytest.mark.parametrize("match_threshold", (0.9, 0.7, 0.5, 0.1))
    def test_match_threshold_is_inert_for_this_shape(self, match_threshold):
        """The retired remedy, pinned as a no-op so it cannot be re-published."""
        original = _Contact.match_threshold
        try:
            _Contact.match_threshold = match_threshold
            cm = self._compare()
        finally:
            _Contact.match_threshold = original
        assert (cm["overall"]["tp"], cm["overall"]["fd"]) == (2, 0)
        assert (cm["aggregate"]["tp"], cm["aggregate"]["fd"]) == (3, 1)


class _Header(StructuredModel):
    """A document with fields BESIDE the list, which is the ordinary shape.

    Every other fixture in this file is a model whose only field is the list, and
    that shape hides that `overall` at the root sums the node's direct children, so
    header leaves and item pairings land in one count.
    """

    invoice_id: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    vendor: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    date: Optional[str] = ComparableField(
        comparator=ExactComparator(), threshold=1.0, default=None
    )
    lines: Optional[List[Line]] = ComparableField(default=None)


def _header_doc(item_count: int, rejected: int, vendor_wrong: bool = False):
    """Three header leaves beside a list of `item_count` items, `rejected` of them bad.

    `vendor_wrong` breaks one HEADER field. Needed because a correct header leaf has
    `overall['tp'] == 1`, so a document built without it cannot tell the published
    unit condition from the retired `overall['tp'] == 0` one -- the failing primitive
    is the only node where those two disagree.
    """

    def item(index: int, wrong: bool) -> Line:
        values = {name: f"{name}{index}" for name in FIELDS}
        if wrong:
            values["tax"] = "WRONG"
            values["total"] = "WRONG"
        return Line(**values)

    common = {"invoice_id": "i", "date": "d"}
    gt = _Header(
        **common, vendor="v", lines=[item(i, False) for i in range(item_count)]
    )
    pred = _Header(
        **common,
        vendor="WRONG" if vendor_wrong else "v",
        lines=[item(i, i < rejected) for i in range(item_count)],
    )
    return gt.compare_with(pred, include_confusion_matrix=True)["confusion_matrix"]


class TestTheRootMixesHeaderLeavesWithItemPairings:
    """`overall` at the root is not a count of list items.

    The published lookup row said "How many list items did the model find? ->
    `overall`", which is true only of a model whose sole field is the list. Add the
    header fields a real invoice has and the root count silently becomes the sum of
    two different units.
    """

    def test_the_root_count_is_leaves_plus_pairings(self):
        cm = _header_doc(item_count=5, rejected=0)
        assert cm["overall"]["tp"] == 8  # 3 header leaves + 5 item pairings

    def test_the_list_field_is_the_node_that_counts_items(self):
        cm = _header_doc(item_count=5, rejected=0)
        assert cm["fields"]["lines"]["overall"]["tp"] == 5

    def test_so_the_two_disagree_and_only_one_answers_the_question(self):
        cm = _header_doc(item_count=5, rejected=0)
        assert cm["overall"]["tp"] != cm["fields"]["lines"]["overall"]["tp"]


class TestAnAcceptedSubtreeCanCoincideToo:
    """The case that actually falsifies "coincide only where nothing is left to expand".

    A nested object holding exactly ONE leaf: the object is one row on `overall` and
    its single leaf is one row on `aggregate`, so the two agree while the subtree is
    accepted AND descended into. The published rule characterised coincidence by the
    absence of an expandable subtree, and this shape has one.
    """

    @staticmethod
    def _one_leaf_doc():
        Kid = type(
            "Kid",
            (StructuredModel,),
            {
                "__annotations__": {"a": Optional[str]},
                "match_threshold": 0.5,
                "a": ComparableField(
                    comparator=ExactComparator(), threshold=1.0, default=None
                ),
            },
        )
        Doc = type(
            "Doc",
            (StructuredModel,),
            {
                "__annotations__": {"kid": Optional[Kid]},
                "kid": ComparableField(
                    comparator=ExactComparator(), threshold=1.0, default=None
                ),
            },
        )
        return Doc, Kid

    def _cm(self):
        Doc, Kid = self._one_leaf_doc()
        return Doc(kid=Kid(a="x")).compare_with(
            Doc(kid=Kid(a="x")), include_confusion_matrix=True
        )["confusion_matrix"]

    def test_an_accepted_single_leaf_subtree_also_coincides(self):
        cm = self._cm()
        assert (cm["overall"]["tp"], cm["overall"]["fd"]) == (1, 0)
        assert (cm["aggregate"]["tp"], cm["aggregate"]["fd"]) == (1, 0)

    def test_and_that_subtree_really_was_expanded(self):
        """Without this the case would be indistinguishable from a childless node."""
        cm = self._cm()
        assert sorted(cm["fields"]["kid"]["fields"].keys()) == ["a"]

    def test_and_it_really_was_accepted(self):
        """A rejected subtree would coincide for the uninteresting reason."""
        cm = self._cm()
        assert cm["fields"]["kid"]["overall"]["fd"] == 0
        assert cm["fields"]["kid"]["overall"]["tp"] == 1
