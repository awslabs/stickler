import pytest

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
    for real in ("February 28, 2023", "March 1, 2023", "February 29, 2024"):
        assert cmp.compare("February 29, 2023", real) == 0.0
    # Not a date, so an exact copy matches as text (#916).
    assert cmp.compare("February 29, 2023", "February 29, 2023") == 1.0


def test_february_30_is_still_rejected():
    cmp = DateComparator()
    for real in ("February 28", "February 29", "March 1", "March 2"):
        assert cmp.compare("February 30", real) == 0.0
    assert cmp.compare("February 30", "February 30") == 1.0


def test_yearless_range_across_february_matches_year_bearing_non_leap_year():
    partial = DateComparator(allow_partial_year=True)
    assert partial.compare(
        "Feb 28 to Mar 1", "Feb 28, 2023 to Mar 1, 2023"
    ) == pytest.approx(0.7)


def test_yearless_range_february_to_march_matches_year_bearing():
    partial = DateComparator(allow_partial_year=True)
    assert partial.compare(
        "Feb 1 to Mar 31", "Feb 1, 2023 to Mar 31, 2023"
    ) == pytest.approx(0.7)


def test_yearless_range_full_year_matches_year_bearing():
    partial = DateComparator(allow_partial_year=True)
    assert partial.compare(
        "Jan 1 to Dec 31", "Jan 1, 2023 to Dec 31, 2023"
    ) == pytest.approx(0.7)


def test_yearless_range_across_february_keeps_overlap_score():
    cmp = DateComparator()
    assert cmp.compare("Feb 27 to Mar 1", "Feb 27 to Feb 28") == pytest.approx(
        2 / 3
    )


def test_yearless_range_naming_february_29_still_matches_itself():
    cmp = DateComparator()
    assert cmp.compare("Feb 28 to Feb 29", "Feb 28 to Feb 29") == 1.0


def test_yearless_range_with_time_zone_on_one_end_matches_itself():
    cmp = DateComparator()
    value = "March 10 9:00 AM to March 19 5:00 PM UTC"
    assert cmp.compare(value, value) == 1.0


def test_yearless_range_with_time_zone_and_no_time_matches_itself():
    cmp = DateComparator()
    value = "Mar 10 to Mar 19 17:00Z"
    assert cmp.compare(value, value) == 1.0


def test_yearless_range_with_time_zone_matches_plain_dates():
    cmp = DateComparator()
    assert (
        cmp.compare(
            "March 10 9:00 AM to March 19 5:00 PM UTC",
            "March 10 to March 19",
        )
        == 1.0
    )
