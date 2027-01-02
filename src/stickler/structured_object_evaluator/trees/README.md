# ANLS* Tree Implementation

Implements the recursive ANLS* tree used by `ANLSStarComparator` and `anls_score()`.

## Files

- `base.py`: `ANLSTree` base class, `make_tree()` factory, and `anls()` returning `(sum(nls_list) / pairwise_len, closest_gt, key_scores)` (1.0 when `pairwise_len == 0`).
- `leaf_tree.py`: `ANLSLeaf` compares primitive leaves as normalized strings with `threshold` (tau) cutoff; short-circuits `_UNSCOREABLE` to `0.0`.
- `none_tree.py`: `ANLSNone` represents `None` and treats `None`, `""`, `[]`, and `{}` as None-like via `check_if_none()`.
- `dict_tree.py`: `ANLSDict` aligns keys across the union of both dicts. Both `nls_list()` and `pairwise_len()` skip keys absent from ground truth whose prediction value satisfies `ANLSNone.check_if_none()` via `_is_hallucinated_none_key()`, keeping numerator and denominator aligned.
- `list_tree.py`: `ANLSList` pairs elements using `solve_assignment()` with a range check for scores in `[0, 1]` and an exact-match tie-break.
- `tuple_tree.py`: `ANLSTuple` represents 1-of-n ground-truth alternatives (disallowed on prediction side).

## Invariants

- Any key skipped in `ANLSDict.nls_list()` must also be skipped in `ANLSDict.pairwise_len()`, otherwise `anls()` divides a shorter numerator by a longer denominator.
- `anls_score()` keeps the 1-of-n ground-truth tuple contract; `ANLSStarComparator` normalizes both sides to JSON before building trees.
