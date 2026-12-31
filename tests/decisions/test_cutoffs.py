"""``cutoff_table`` and ``disagreements`` on plain arrays, against hand-counted values."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

from stickler.decisions import cutoff_table, disagreements
from stickler.decisions.escalate import DEFAULT_TAUS

# Six yes/no answers, one per case. Wrong: the 0.8 and the 0.6.
P = [0.99, 0.9, 0.9, 0.8, 0.7, 0.6]
ANSWERS = [True, False, True, True, False, False]
GOLD = [True, False, True, False, False, True]


def _random(n_cases=80, per_case=3, seed=0):
    rng = np.random.default_rng(seed)
    n = n_cases * per_case
    p = rng.uniform(0.5, 1.0, n)
    gold = rng.random(n) < 0.5
    right = rng.random(n) < p
    return p, np.where(right, gold, ~gold), gold, np.repeat(np.arange(n_cases), per_case)


# The table


def test_rows_match_hand_counts():
    table = cutoff_table(P, ANSWERS, GOLD, cutoffs=[0.5, 0.8, 0.9])
    counts = [(r.cutoff, r.accepted, r.escalated, r.errors_escalated, r.errors_total) for r in table.rows]
    assert counts == [(0.5, 6, 0, 0, 2), (0.8, 4, 2, 1, 2), (0.9, 3, 3, 2, 2)]
    assert [r.coverage for r in table.rows] == pytest.approx([1.0, 4 / 6, 0.5])
    assert [r.error_rate for r in table.rows] == pytest.approx([2 / 6, 1 / 4, 0.0])
    assert table.n_total == 6


def test_probability_equal_to_the_cutoff_is_accepted():
    # 1 - 0.1 and 1 - 0.43 carry floating-point noise; both must tie with their cut-off.
    table = cutoff_table([1 - 0.1, 1 - 0.43], [False, False], [False, False], cutoffs=[0.57, 0.9])
    assert [r.accepted for r in table.rows] == [2, 1]


@pytest.mark.parametrize(
    "probability, cutoff",
    [(1 - 0.43, 1 - 0.43), (0.6, np.arange(0.5, 0.75, 0.05)[2]), (0.3 * 3, 0.9), (0.9, 0.3 * 3)],
)
def test_cutoffs_are_rounded_as_probabilities_are(probability, cutoff):
    row = cutoff_table([probability], ["a"], ["a"], cutoffs=[cutoff]).rows[0]
    assert row.accepted == 1
    assert row.cutoff == round(cutoff, 12)


def test_cutoffs_may_be_a_generator():
    table = cutoff_table(P, ANSWERS, GOLD, by=["q"] * 6, cutoffs=(c for c in [0.5, 0.9]))
    assert [r.cutoff for r in table.rows] == [r.cutoff for r in table.by["q"].rows] == [0.5, 0.9]


def test_default_cutoffs_are_those_of_accept_or_escalate():
    assert tuple(r.cutoff for r in cutoff_table(P, ANSWERS, GOLD).rows) == DEFAULT_TAUS


@pytest.mark.parametrize("answer", [True, False])
def test_yes_no_probability_may_be_just_under_one_half(answer):
    # P(yes) and P(no) may sum to 0.99, so the likelier one can be 0.495.
    assert cutoff_table([0.495], [answer], [answer], cutoffs=[0.4]).rows[0].accepted == 1
    with pytest.raises(ValueError, match="yes/no answer cannot have probability"):
        cutoff_table([0.4949], [answer], [answer])


def test_choice_answers_may_have_a_probability_below_one_half():
    table = cutoff_table([0.4, 0.35], ["a", "b"], ["a", "c"], cutoffs=[0.3, 0.4])
    assert [(r.accepted, r.errors_escalated) for r in table.rows] == [(2, 0), (1, 1)]


def test_nothing_accepted_has_no_error_rate_or_bound():
    row = cutoff_table([0.6], ["a"], ["b"], cutoffs=[0.9]).rows[0]
    assert (row.accepted, row.error_rate, row.error_upper) == (0, None, None)


def test_no_rows():
    row = cutoff_table([], [], [], cutoffs=[0.9]).rows[0]
    assert (row.accepted, row.coverage, row.error_upper) == (0, None, None)


# Rows that are always escalated


@pytest.mark.parametrize("nothing", [None, float("nan")])
def test_no_probability_is_escalated_at_every_cutoff(nothing):
    # Two rows with nothing to gate on: one right, one wrong. Only the wrong one is a mistake.
    table = cutoff_table(
        [0.9, nothing, nothing], ["a", "n/a", "n/a"], ["a", "n/a", "a"], cutoffs=[0.0, 0.5]
    )
    for row in table.rows:
        assert (row.accepted, row.escalated) == (1, 2)
        assert (row.errors_escalated, row.errors_total) == (1, 1)
        assert row.coverage == pytest.approx(1 / 3)


@pytest.mark.parametrize("nothing", [None, float("nan")])
def test_missing_answer_is_an_escalated_mistake(nothing):
    row = cutoff_table([0.9, None], ["a", nothing], ["a", "a"], cutoffs=[0.5]).rows[0]
    assert (row.accepted, row.escalated, row.errors_escalated, row.errors_total) == (1, 1, 1, 1)


def test_pandas_na_is_missing():
    pd = pytest.importorskip("pandas")
    answers = pd.Series(["a", pd.NA], dtype="string")
    row = cutoff_table([0.9, None], answers, ["a", "a"], cutoffs=[0.5]).rows[0]
    assert (row.accepted, row.escalated, row.errors_escalated, row.errors_total) == (1, 1, 1, 1)
    with pytest.raises(ValueError, match="Row 1 has no case id"):
        cutoff_table([0.9, 0.9], ["a", "a"], ["a", "a"], case_ids=pd.Series([1, pd.NA], dtype="Int64"))


# The upper bound


def _bound(errors, n, **kwargs):
    gold = ["b"] * errors + ["a"] * (n - errors)
    return cutoff_table([0.9] * n, ["a"] * n, gold, cutoffs=[0.5], **kwargs).rows[0].error_upper


@pytest.mark.parametrize("n", [1, 2, 20, 60, 1000])
def test_zero_errors_bound_is_exact(n):
    assert _bound(0, n) == pytest.approx(1 - 0.05 ** (1 / n), abs=1e-12)


def test_one_error_in_sixty():
    assert _bound(1, 60) == pytest.approx(0.0766, abs=5e-5)


@pytest.mark.parametrize("n", [1, 7, 60, 5000])
def test_bound_matches_scipy(n):
    stats = pytest.importorskip("scipy.stats")
    for errors in {0, min(1, n - 1), n // 3, n - 1}:
        expected = stats.beta.ppf(0.95, errors + 1, n - errors)
        assert _bound(errors, n) == pytest.approx(expected, abs=1e-9)
    assert _bound(n, n) == 1.0


def test_bound_rises_with_every_error():
    bounds = [_bound(errors, 40) for errors in range(41)]
    assert all(a < b for a, b in zip(bounds, bounds[1:]))
    assert all(bound > errors / 40 for errors, bound in enumerate(bounds[:-1]))


def test_bound_covers_the_true_rate_when_mistakes_are_few():
    # Chance, over runs of 60 cases with a true rate of 6%, that the bound is at least 6%.
    n, rate = 60, 0.06
    chance = [math.comb(n, k) * rate**k * (1 - rate) ** (n - k) for k in range(n + 1)]
    assert sum(c for k, c in enumerate(chance) if _bound(k, n) >= rate) >= 0.95


def test_bound_counts_cases_not_rows():
    # 60 answers about 20 cases; 3 wrong of 60 is the rate of 1 wrong of 20, and 4 rounds up to 2.
    case_ids = list(range(20)) * 3
    assert _bound(0, 60, case_ids=case_ids) == _bound(0, 20)
    assert _bound(3, 60, case_ids=case_ids) == _bound(1, 20)
    assert _bound(4, 60, case_ids=case_ids) == _bound(2, 20)


def test_bound_rises_with_every_error_when_cases_repeat():
    bounds = [_bound(errors, 60, case_ids=[i // 3 for i in range(60)]) for errors in range(61)]
    assert bounds == sorted(bounds) and bounds[0] < bounds[1]


def test_one_accepted_case_with_a_mistake_bounds_nothing():
    assert _bound(1, 10, case_ids=["t1"] * 10) == 1.0


# One table per group


def test_group_table_equals_the_table_of_its_rows_alone():
    p, answers, gold, cases = _random()
    questions = np.tile(["harmful", "on_topic", "polite"], 80)
    table = cutoff_table(p, answers, gold, case_ids=cases, by=questions)
    assert list(table.by) == ["harmful", "on_topic", "polite"]
    for name, group in table.by.items():
        mine = questions == name
        assert group == cutoff_table(p[mine], answers[mine], gold[mine], case_ids=cases[mine])
    # The pooled table is unchanged by grouping.
    assert table.rows == cutoff_table(p, answers, gold, case_ids=cases).rows


def test_a_weak_question_shows_in_its_own_table_only():
    answers, gold = ["a"] * 200, ["a"] * 190 + ["b"] * 10
    table = cutoff_table([0.9] * 200, answers, gold, by=["good"] * 180 + ["weak"] * 20, cutoffs=[0.5])
    assert table.rows[0].error_rate == pytest.approx(0.05)
    assert table.by["good"].rows[0].error_rate == 0.0
    assert table.by["weak"].rows[0].error_rate == pytest.approx(0.5)


@pytest.mark.parametrize("nothing", [None, float("nan"), np.float64("nan")])
def test_missing_groups_are_one_group(nothing):
    answers = ["a", nothing, float("nan"), None]
    table = cutoff_table([0.9, None, None, None], answers, ["a"] * 4, by=answers, cutoffs=[0.5])
    assert {name: group.n_total for name, group in table.by.items()} == {"a": 1, None: 3}


def test_pandas_na_groups_with_none():
    pd = pytest.importorskip("pandas")
    table = cutoff_table([0.9] * 3, ["a"] * 3, ["a"] * 3, by=[pd.NA, None, float("nan")])
    assert {name: group.n_total for name, group in table.by.items()} == {None: 3}


@pytest.mark.parametrize("by", [[True, 1], [0, False], [np.True_, np.int64(1)], [True, 1.0]])
def test_groups_may_not_mix_bools_and_numbers(by):
    with pytest.raises(ValueError, match="by mixes True or False with numbers"):
        cutoff_table([0.9] * 2, ["a"] * 2, ["a"] * 2, by=by)


def test_bool_groups_may_have_missing_values():
    table = cutoff_table([0.9] * 3, ["a"] * 3, ["a"] * 3, by=[True, False, float("nan")])
    assert list(table.by) == [True, False, None]


# Wording


def test_labels_wording():
    text = cutoff_table(P, ANSWERS, GOLD, by=["q"] * 6).table()
    assert "wrong among those" in text and "mistakes escalated" in text
    assert "disagree" not in text
    assert "all  (n=6)" in text and "q  (n=6)" in text
    assert text.endswith("upper bound: 95% one-sided, exact")


def test_bound_is_called_approximate_when_a_case_has_several_rows():
    # t1 has a row in each group, so only the pooled table is approximate.
    table = cutoff_table([0.9] * 3, ["a"] * 3, ["a"] * 3, case_ids=["t1", "t2", "t1"], by=["q", "q", "r"])
    assert (table.exact, table.by["q"].exact, table.by["r"].exact) == (False, True, True)
    assert table.table().endswith("upper bound: 95% one-sided, approximate: some cases have several rows")


def test_close_cutoffs_print_differently():
    text = cutoff_table(P, ANSWERS, GOLD, cutoffs=[0.99995, 0.99999]).table()
    assert "  0.99995  " in text and "  0.99999  " in text


def test_judge_wording_changes_only_the_words():
    labels = cutoff_table(P, ANSWERS, GOLD, by=["q"] * 6)
    judge = cutoff_table(P, ANSWERS, GOLD, by=["q"] * 6, reference="judge")
    text = judge.table()
    assert "disagree among those" in text and "disagreements escalated" in text
    assert "wrong" not in text and "mistake" not in text
    assert judge.rows == labels.rows


def test_guide_example_prints_what_the_guide_shows(capsys):
    guide = Path(__file__).parents[2] / "docs/docs/Guides/Evaluation/decision-models.md"
    section = guide.read_text(encoding="utf-8").split("## Cut-off tables from plain arrays")[1]
    code, shown = re.search(r"```python\n(.*?)```\s+```\n(.*?)```", section, re.S).groups()
    exec(code, {})  # nosec B102
    assert capsys.readouterr().out.strip() == shown.strip()


def test_guide_range_escalates_what_the_table_does():
    guide = Path(__file__).parents[2] / "docs/docs/Guides/Evaluation/decision-models.md"
    section = guide.read_text(encoding="utf-8").split("### Turning a cut-off into a range to escalate")[1]
    ns = {"cutoff_table": cutoff_table}
    exec(re.search(r"```python\n(.*?)```", section, re.S).group(1), ns)  # nosec B102
    by, escalated = ns["table"].by, [p for p in ns["p_true"] if ns["low"] <= p <= ns["high"]]
    assert escalated == [0.11, 0.17]
    assert (by["pass"].rows[1].escalated, by["fail"].rows[0].escalated) == (1, 1)
    assert (by["pass"].rows[1].errors_escalated, by["fail"].rows[0].errors_escalated) == (1, 1)


@pytest.mark.parametrize(
    "c_low, c_high, expected",
    [
        (0.92, 0.20, [0.11, 0.14, 0.17]),  # each end on its own side of the line
        (0.5, 0.6, [0.17, 0.30, 0.35]),  # 1 - c_low is above the line
        (0.92, 0.05, [0.11, 0.14]),  # c_high is below the line
        (0.5, 0.05, []),  # both cross it, so nothing is escalated
    ],
)
def test_guide_range_stays_on_each_side_of_the_pass_line(c_low, c_high, expected):
    guide = Path(__file__).parents[2] / "docs/docs/Guides/Evaluation/decision-models.md"
    section = guide.read_text(encoding="utf-8").split("### Turning a cut-off into a range to escalate")[1]
    row = re.search(r"pass/fail verdict \(below\) \| `(.*?)` \| `(.*?)` \|", section).groups()
    example = re.search(r"^low = (.*)\nhigh = (.*)$", section, re.M).groups()
    assert row == example
    line = 0.14
    low, high = (eval(end, {"line": line, "c_low": c_low, "c_high": c_high}) for end in row)  # nosec B307

    p_true = [0.02, 0.08, 0.11, line, 0.17, 0.30, 0.35, 0.6, 0.93]
    verdicts = ["pass" if p <= line else "fail" for p in p_true]
    own_side = [1 - p if v == "pass" else p for p, v in zip(p_true, verdicts)]
    table = cutoff_table(own_side, verdicts, verdicts, by=p_true, cutoffs=[c_low, c_high])
    by_table = [p for p, v in zip(p_true, verdicts) if table.by[p].rows[v == "fail"].escalated]
    assert [p for p in p_true if low <= p <= high] == by_table == expected


# Invalid input


@pytest.mark.parametrize(
    "args, kwargs, message",
    [
        (([0.9], ["a", "b"], ["a", "b"]), {}, "one entry per answer"),
        (([0.9], ["a"], ["a"]), {"case_ids": [1, 2]}, "one entry per answer"),
        (([0.9], ["a"], ["a"]), {"by": []}, "one entry per answer"),
        (([[0.1, 0.9]], ["a"], ["a"]), {}, "one number per answer"),
        (([1.2], ["a"], ["a"]), {}, r"Row 0: probability must be in \[0, 1\]"),
        (([-0.1], ["a"], ["a"]), {}, r"Row 0: probability must be in \[0, 1\]"),
        (([0.9], ["a"], [None]), {}, "Row 0 has no gold answer"),
        (([0.9], ["a"], [float("nan")]), {}, "Row 0 has no gold answer"),
        (([0.9, 0.9], ["a", "a"], ["a", "a"]), {"case_ids": ["t1", None]}, "Row 1 has no case id"),
        (([0.9], ["a"], ["a"]), {"case_ids": [float("nan")]}, "Row 0 has no case id"),
        (([0.9], [None], ["a"]), {}, "a probability but no answer"),
        (([0.9], [float("nan")], ["a"]), {}, "a probability but no answer"),
        (([0.9], ["true"], [True]), {}, "different types"),
        (([0.9], [1], [True]), {}, "different types"),
        (([0.1], [False], [False]), {}, r"1 - P\(yes\)"),
        (([0.9], ["a"], ["a"]), {"cutoffs": [1.5]}, "cutoffs must all be in"),
        (([0.9], ["a"], ["a"]), {"cutoffs": [float("nan")]}, "cutoffs must all be in"),
        (([0.9], ["a"], ["a"]), {"reference": "human"}, "reference must be one of"),
    ],
)
def test_invalid_input_raises(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        cutoff_table(*args, **kwargs)


# disagreements


def test_disagreements_lists_cases_in_input_order():
    answers = ["a", "b", None, "a", "b", float("nan")]
    gold = ["b", "b", "a", "a", "a", "a"]
    assert disagreements(answers, gold, ["t9", "t2", "t3", "t4", "t1", "t5"]) == ["t9", "t1"]


def test_disagreements_checks_its_input():
    with pytest.raises(ValueError, match="one entry per answer"):
        disagreements(["a"], ["a"], [])
    with pytest.raises(ValueError, match="different types"):
        disagreements(["true"], [True], ["t1"])
    with pytest.raises(ValueError, match="no gold answer"):
        disagreements([1.0], [float("nan")], ["t1"])
    with pytest.raises(ValueError, match="no case id"):
        disagreements(["a"], ["b"], [None])
