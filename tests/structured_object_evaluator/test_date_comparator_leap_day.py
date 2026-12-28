from stickler.comparators import DateComparator


def test_yearless_february_29_matches_itself():
    cmp = DateComparator()
    assert cmp.compare("February 29", "February 29") == 1.0


def test_yearless_february_29_with_leap_year_partial_credit():
    partial = DateComparator(allow_partial_year=True)
    assert partial.compare("February 29", "February 29, 2024") == 0.7


def test_yearless_february_29_without_partial_year_is_zero():
    cmp = DateComparator()
    assert cmp.compare("February 29", "February 29, 2024") == 0.0


def test_explicit_february_29_in_non_leap_year_is_zero():
    cmp = DateComparator()
    assert cmp.compare("February 29, 2023", "February 29, 2023") == 0.0


def test_february_30_is_still_rejected():
    cmp = DateComparator()
    assert cmp.compare("February 30", "February 30") == 0.0
