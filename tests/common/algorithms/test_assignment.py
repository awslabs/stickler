"""The assignment solver: optimal, repeatable, and strict about its input."""

import copy

import numpy as np
import pytest

from stickler.algorithms.assignment import solve_assignment


def _total(cost, pairs):
    return sum(cost[row][column] for row, column in pairs)


def _matrices(kind, count=300):
    rng = np.random.default_rng(11)
    for _ in range(count):
        shape = tuple(rng.integers(1, 13, 2))
        if kind == "random":
            yield rng.random(shape)
        elif kind == "tied":
            yield rng.integers(0, 4, shape) / 4
        elif kind == "sparse":
            yield np.where(rng.random(shape) < 0.8, 1.0, rng.random(shape))
        elif kind == "negative and large":
            yield rng.uniform(-1e6, 1e6, shape)
        elif kind == "tiny differences":
            yield 0.5 + rng.integers(0, 50, shape) * 1e-12
        else:
            # Every chain of moves is long, the slowest case for the method.
            yield np.outer(np.arange(1, shape[0] + 1), np.arange(1, shape[1] + 1)) / 144


@pytest.mark.parametrize(
    "kind",
    ["random", "tied", "sparse", "negative and large", "tiny differences", "product"],
)
def test_the_total_is_as_low_as_scipys(kind):
    optimize = pytest.importorskip("scipy.optimize")
    for cost in _matrices(kind):
        pairs = solve_assignment(cost.tolist())
        rows, columns = zip(*pairs)
        assert len(pairs) == min(cost.shape)
        assert list(rows) == sorted(set(rows))
        assert len(set(columns)) == len(columns)
        best = cost[optimize.linear_sum_assignment(cost)].sum()
        assert _total(cost, pairs) == pytest.approx(best, rel=1e-13, abs=1e-13)


def test_a_long_list_matches_scipy():
    optimize = pytest.importorskip("scipy.optimize")
    cost = np.random.default_rng(1).random((120, 150))
    for matrix in (cost, cost.T):
        best = matrix[optimize.linear_sum_assignment(matrix)].sum()
        assert _total(matrix, solve_assignment(matrix.tolist())) == pytest.approx(best)


def test_a_cheap_column_is_given_up_when_the_whole_is_cheaper():
    # Taking the lowest cost first, row 0 with column 0, would total 101.
    assert solve_assignment([[1, 2], [3, 100]]) == [(0, 1), (1, 0)]


@pytest.mark.parametrize(
    "cost, pairs",
    [
        ([], []),
        ([[], []], []),
        ([[7]], [(0, 0)]),
        ([[3, 1, 2]], [(0, 1)]),
        ([[3], [1], [2]], [(1, 0)]),
        ([[0, 0], [0, 0]], [(0, 0), (1, 1)]),
    ],
)
def test_small_shapes(cost, pairs):
    before = copy.deepcopy(cost)
    assert solve_assignment(cost) == pairs
    assert cost == before


def test_a_tie_takes_a_free_column_before_moving_a_placed_row():
    # Row 1 can have column 0 or 2 for nothing, and row 0 already has column 0.
    # Moving row 0 instead costs a longer search for every row of a tied matrix.
    assert solve_assignment([[0, 0, 0], [0, 1, 0]]) == [(0, 0), (1, 2)]


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_a_cost_that_is_not_finite_raises(value):
    with pytest.raises(ValueError, match="finite"):
        solve_assignment([[0.0, value], [1.0, 0.0]])


@pytest.mark.parametrize("cost", [[[0.0, 1.0], [1.0]], [[1.0], []], [[], [1.0]]])
def test_rows_of_different_lengths_raise(cost):
    with pytest.raises(ValueError, match="rectangular"):
        solve_assignment(cost)
