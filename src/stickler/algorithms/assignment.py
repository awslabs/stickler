"""The assignment solver behind every list comparison."""

import math
from typing import List, Sequence, Tuple


def solve_assignment(cost: Sequence[Sequence[float]]) -> List[Tuple[int, int]]:
    """Pair rows with columns so that the total cost is as low as it can be.

    Args:
        cost: ``cost[row][column]``, a rectangular matrix of finite numbers.

    Returns:
        ``min(rows, columns)`` pairs of ``(row, column)``, sorted by row. Among
        pairings with the same total, the choice depends only on ``cost``.

    Raises:
        ValueError: If the matrix is not rectangular or a cost is not finite.

    This is the shortest augmenting path method (Jonker and Volgenant, 1987;
    Crouse, 2016), O(n^3) in the worst case. Rows are placed one at a time. If a
    row's best column is taken, the search follows the cheapest chain of moves
    that frees a column. ``row_price`` and ``column_price`` keep every reduced
    cost ``cost - row_price - column_price`` at zero or above, which is what
    makes the cheapest chain optimal for all the rows placed so far.
    """
    rows = [[float(value) for value in row] for row in cost]
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("cost must be rectangular: its rows differ in length")
    if not rows or not rows[0]:
        return []
    if not all(math.isfinite(value) for row in rows for value in row):
        raise ValueError("every cost must be a finite number")

    # Every row gets a column, so the shorter side has to be the rows.
    transposed = len(rows) > len(rows[0])
    if transposed:
        rows = [list(column) for column in zip(*rows)]
    n_rows, n_columns = len(rows), len(rows[0])

    row_price = [0.0] * n_rows
    column_price = [0.0] * n_columns
    column_of = [-1] * n_rows
    row_of = [-1] * n_columns

    for new_row in range(n_rows):
        distance = [math.inf] * n_columns  # cheapest chain found to each column
        reached_from = [-1] * n_columns  # the row before the column on that chain
        open_columns = list(range(n_columns))
        visited_columns: List[int] = []
        row, travelled = new_row, 0.0
        while True:
            costs, base = rows[row], travelled - row_price[row]
            nearest, nearest_at, taken = math.inf, 0, False
            for at, column in enumerate(open_columns):
                reach = distance[column]
                through_row = base + costs[column] - column_price[column]
                if through_row < reach:
                    distance[column] = reach = through_row
                    reached_from[column] = row
                if reach < nearest:
                    nearest, nearest_at = reach, at
                    taken = row_of[column] >= 0
                elif taken and reach == nearest and row_of[column] < 0:
                    # A free column ends the search. Without this, every row of
                    # an all-equal matrix would walk all the rows placed so far.
                    nearest_at, taken = at, False
            travelled = nearest
            column = open_columns.pop(nearest_at)
            if row_of[column] < 0:
                break
            visited_columns.append(column)
            row = row_of[column]

        row_price[new_row] += travelled
        for visited in visited_columns:
            slack = travelled - distance[visited]
            row_price[row_of[visited]] += slack
            column_price[visited] -= slack

        # Walk the chain back, moving each row on it to the column it reached.
        while True:
            row = reached_from[column]
            row_of[column] = row
            column_of[row], column = column, column_of[row]
            if row == new_row:
                break

    pairs = list(enumerate(column_of))
    return sorted((column, row) for row, column in pairs) if transposed else pairs
