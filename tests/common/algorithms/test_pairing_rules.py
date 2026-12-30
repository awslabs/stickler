"""The pairing rules, checked against every possible pairing of small lists.

In order: pair as many allowed items as possible, then the highest total
similarity, then the most pairs meeting the bar, then the highest similarity
over those pairs.
"""

import random
from itertools import permutations
from typing import List

import pytest

from stickler import ComparableField, StructuredModel
from stickler.algorithms.hungarian import HungarianMatcher
from stickler.comparators.base import BaseComparator
from stickler.comparators.exact import ExactComparator

BAR = 0.6


class _Table(BaseComparator):
    """Scores item ``i`` against item ``j`` as ``scores[i][j]``."""

    def __init__(self, scores):
        super().__init__()
        self.scores = scores

    def _compare(self, str1, str2) -> float:
        return self.scores[int(str1)][int(str2)]


def _rank(pairs, scores):
    kept = [scores[i][j] for i, j in pairs]
    met = [score for score in kept if score >= BAR]
    # Totals are at least 1e-8 apart or equal, so nine decimals tells them apart.
    return len(kept), round(sum(kept), 9), len(met), round(sum(met), 9)


def _best_rank(scores, excluded):
    n, m = len(scores), len(scores[0])
    if n <= m:
        pairings = (list(enumerate(chosen)) for chosen in permutations(range(m), n))
    else:
        pairings = (
            [(i, j) for j, i in enumerate(chosen)]
            for chosen in permutations(range(n), m)
        )
    return max(
        _rank([pair for pair in pairing if pair not in excluded], scores)
        for pairing in pairings
    )


@pytest.mark.parametrize("step", [0, 1e-8], ids=["ties", "near ties"])
@pytest.mark.parametrize("veto", [0, 0.3], ids=["all allowed", "some excluded"])
def test_the_pairing_is_the_best_of_all_of_them(step, veto):
    rng = random.Random(7)
    for _ in range(400):
        n, m = rng.randint(1, 4), rng.randint(1, 4)
        scores = [
            [rng.randint(1, 7) / 8 + rng.randint(-3, 3) * step for _ in range(m)]
            for _ in range(n)
        ]
        excluded = {(i, j) for i in range(n) for j in range(m) if rng.random() < veto}
        matcher = HungarianMatcher(
            _Table(scores),
            is_pair_excluded=lambda a, b, x=excluded: (int(a), int(b)) in x,
        )
        matcher._tie_break_threshold = BAR
        pairs, _ = matcher.match([str(i) for i in range(n)], [str(j) for j in range(m)])

        assert not excluded.intersection(pairs)
        assert _rank(pairs, scores) == _best_rank(scores, excluded), scores


def test_shuffling_model_lists_changes_no_count():
    class Item(StructuredModel):
        match_threshold = BAR
        a: str = ComparableField(comparator=ExactComparator(), threshold=1.0)
        b: str = ComparableField(comparator=ExactComparator(), threshold=1.0)
        c: str = ComparableField(comparator=ExactComparator(), threshold=1.0)

    class Doc(StructuredModel):
        items: List[Item] = ComparableField()

    rng = random.Random(3)

    def items():
        return [
            Item(**{name: rng.choice("xy") for name in "abc"})
            for _ in range(rng.randint(1, 5))
        ]

    def counts(gt, pred):
        result = Doc(items=gt).compare_with(
            Doc(items=pred), include_confusion_matrix=True
        )
        overall = result["confusion_matrix"]["fields"]["items"]["overall"]
        return [overall[name] for name in ("tp", "fd", "fa", "fn")]

    for _ in range(150):
        gt, pred = items(), items()
        expected = counts(gt, pred)
        for _ in range(4):
            shuffled = rng.sample(gt, len(gt)), rng.sample(pred, len(pred))
            assert counts(*shuffled) == expected
