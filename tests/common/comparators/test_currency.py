"""Tests for CurrencyComparator (#890)."""

import time
from decimal import Decimal

import pytest

from stickler import ComparableField, CurrencyComparator, StructuredModel
from stickler.comparators import NumericComparator, currency
from stickler.comparators.numeric import _CURRENCY_CODES, _CURRENCY_SYMBOLS


def read(value, **settings):
    """The amount as text and the currencies of a value, or None."""
    money = CurrencyComparator(**settings)._read(value)
    if money is None:
        return None
    codes = money.currencies
    return money.amount, None if codes is None else set(codes)


class TestScores:
    @pytest.mark.parametrize(
        "first, second, score",
        [
            # The table of #890, with the score each row should have.
            ("$1,250.00", "€1,250.00", 0.0),
            ("100 USD", "100 EUR", 0.0),
            ("1.250,00 €", "EUR 1250.00", 1.0),
            ("1 250,00 kr", "SEK 1250.00", 1.0),
            # A currency against none.
            ("$1,250.00", "1250.00", 0.0),
            ("1.250,00 €", "1250.00", 0.0),
            ("1250.00", "1,250.00", 1.0),
            # A symbol that several currencies share.
            ("$100", "100 CAD", 1.0),
            ("$100", "100 USD", 1.0),
            ("$100", "100 EUR", 0.0),
            ("100 CAD", "100 USD", 0.0),
            ("CA$100", "US$100", 0.0),
            ("CA$100", "$100", 1.0),
            ("100 kr", "100 NOK", 1.0),
            ("¥100", "100 CNY", 1.0),
            ("¥100", "₩100", 0.0),
            # "$" is also how Hong Kong and Macau write their dollars.
            ("$1,250.00", "HKD 1,250.00", 1.0),
            ("$1,250.00", "HK$1,250.00", 1.0),
            ("$1,250.00 HKD", "HKD 1,250.00", 1.0),
            ("$1,250.00", "MOP 1,250.00", 1.0),
            ("HK$100", "US$100", 0.0),
            # Symbols on real invoices that the locale data does not list.
            ("1.250,00 TL", "TRY 1,250.00", 1.0),
            ("1.250,00 TL", "₺1.250,00", 1.0),
            ("1.250,00 TL", "1.250,00 USD", 0.0),
            ("TT$100", "100 TTD", 1.0),
            ("KY$100", "100 KYD", 1.0),
            ("ZK 100", "100 ZMW", 1.0),
            ("TT$100", "US$100", 0.0),
            # The amount counts as well.
            ("$100", "$101", 0.0),
            ("$100", "-$100", 0.0),
            ("($100)", "-$100", 1.0),
            ("$0", "-$0", 1.0),
            # A code that is no longer legal tender is still a currency.
            ("100,00 HRK", "kn 100", 1.0),
            ("100 DEM", "DEM 100,00", 1.0),
            ("100 DEM", "100 EUR", 0.0),
        ],
    )
    def test_score(self, first, second, score):
        comparator = CurrencyComparator()
        assert comparator.compare(first, second) == score
        assert comparator.compare(second, first) == score

    def test_lira_with_and_without_decimals(self):
        comparator = CurrencyComparator(decimal_separator=",")
        assert comparator.compare("1.250,00 TL", "1.250 TL") == 1.0

    def test_an_unreadable_value_matches_only_the_same_text(self):
        comparator = CurrencyComparator()
        assert comparator.compare("$5M", "$5") == 0.0
        assert comparator.compare("$5M", "$5M") == 1.0
        assert comparator.compare("N/A", " N/A ") == 1.0
        assert comparator.compare("N/A", "unknown") == 0.0
        assert comparator.compare("N/A", "$0") == 0.0

    def test_values_that_are_no_text(self):
        comparator = CurrencyComparator()
        assert comparator.compare(1250, "1,250.00") == 1.0
        assert comparator.compare(12.5, Decimal("12.50")) == 1.0
        assert comparator.compare(1250, "$1,250.00") == 0.0
        assert comparator.compare(True, 1) == 0.0
        assert comparator.compare(True, True) == 0.0
        assert comparator.compare(Decimal("NaN"), Decimal("NaN")) == 0.0

    def test_tolerance_is_for_the_amount_only(self):
        cents = CurrencyComparator(absolute_tolerance=0.01)
        assert cents.compare("$10.00", "$10.01") == 1.0
        assert cents.compare("$10.00", "$10.02") == 0.0
        assert cents.compare("$10.00", "€10.00") == 0.0
        percent = CurrencyComparator(relative_tolerance=0.1)
        assert percent.compare("€100", "€110") == 1.0
        assert percent.compare("€100", "€111") == 0.0
        assert percent.compare("€100", "110") == 0.0


class TestAmount:
    @pytest.mark.parametrize(
        "value, amount",
        [
            ("1250", "1250"),
            ("1,250.00", "1250"),
            ("1.250,00", "1250"),
            ("1 250,00", "1250"),
            ("1 250.00", "1250"),
            ("1\u00a0250,00", "1250"),
            ("1\u202f250,00", "1250"),
            ("1'250.00", "1250"),
            ("1’250,00", "1250"),
            ("1,234,567", "1234567"),
            ("1.234.567", "1234567"),
            ("1 234 567", "1234567"),
            ("1.234.567,89", "1234567.89"),
            ("12,50,000.00", "1250000"),
            ("12,50,000", "1250000"),
            (".75", "0.75"),
            (",75", "0.75"),
            ("100.", "100"),
            ("1.2E-7", "0.00000012"),
            ("1.5E+3", "1500"),
            # No group of thousands, so the point or comma is a decimal one.
            ("12.5", "12.5"),
            ("12,5", "12.5"),
            ("1250.500", "1250.5"),
            ("1250,500", "1250.5"),
            ("0.250", "0.25"),
            ("0,250", "0.25"),
            ("1 250.500", "1250.5"),
            # Other scripts.
            ("١٬٢٥٠٫٥٠", "1250.5"),
            ("١٫٢٥٠", "1.25"),
            ("१,२५०.५०", "1250.5"),
            ("１，２５０．５０", "1250.5"),
        ],
    )
    def test_reads_the_same_with_either_setting(self, value, amount):
        assert read(value) == (Decimal(amount), None)
        assert read(value, decimal_separator=",") == (Decimal(amount), None)

    @pytest.mark.parametrize(
        "value, with_point, with_comma",
        [
            ("1.250", "1.25", "1250"),
            ("1,250", "1250", "1.25"),
            ("12.500 €", "12.5", "12500"),
            ("-$100,000", "-100000", "-100"),
        ],
    )
    def test_the_setting_decides_an_ambiguous_separator(
        self, value, with_point, with_comma
    ):
        assert read(value)[0] == Decimal(with_point)
        assert read(value, decimal_separator=",")[0] == Decimal(with_comma)

    @pytest.mark.parametrize(
        "value",
        [
            "1,25,00",
            "1.25,000",
            "1.250.00",
            "1,250.000.00",
            "1 250,000.00",
            "1 25",
            "100 20",
            "0 123",
            "0,123,456",
            "1.2.3",
            "1..2",
            "1/3",
            "2024-01-05",
            "10-20",
            "$5 $6",
            "١٢50",
            "1,250.00 (١٬٢٥٠٫٠٠)",
            "½",
            "5½",
            "5²",
            "１２万円",
            "",
            "$",
            "()",
            "-",
        ],
    )
    def test_not_one_number(self, value):
        assert read(value) is None

    @pytest.mark.parametrize("separator", ["", " ", "'", ".,", None])
    def test_decimal_separator_is_a_point_or_a_comma(self, separator):
        with pytest.raises(ValueError, match="decimal_separator"):
            CurrencyComparator(decimal_separator=separator)


class TestSign:
    @pytest.mark.parametrize(
        "value",
        [
            "-$5",
            "$-5",
            "$ -5",
            "- $5",
            "−$5",
            "$−5",
            "-USD 5",
            "USD -5",
            "-5 USD",
            "($5)",
            "$(5)",
            "(5) USD",
            "( 5 USD )",
            "（5 USD）",
            "(-$5)",
            "-($5)",
            "(US$ 5)",
        ],
    )
    def test_negative(self, value):
        amount, currencies = read(value)
        assert amount == -5
        assert "USD" in currencies

    @pytest.mark.parametrize("value", ["+$5", "$+5", "+5 USD"])
    def test_plus(self, value):
        assert read(value)[0] == 5

    @pytest.mark.parametrize(
        "value",
        [
            "--$5",
            "-$-5",
            "-(-5)",
            "5-",
            "$5-",
            "5 € -",
            "100,-",
            "(5",
            "5)",
            "((5))",
            ")5(",
            "US-$5",
            "5 (USD)",
        ],
    )
    def test_no_guess(self, value):
        """A form that could be a negative or something else never reads as a
        positive amount."""
        assert read(value) is None


class TestCurrency:
    @pytest.mark.parametrize(
        "value, codes",
        [
            ("100 usd", {"USD"}),
            ("USD100", {"USD"}),
            ("100USD", {"USD"}),
            ("US$ 100", {"USD"}),
            ("$ US 100", {"USD"}),
            ("100 $ US", {"USD"}),
            ("US$100 USD", {"USD"}),
            ("$100 CAD", {"CAD"}),
            ("USD $100", {"USD"}),
            ("R$ 100", {"BRL"}),
            ("R 100", {"ZAR"}),
            ("100 F\u202fCFA", {"XAF", "XOF"}),
            ("F CFA 100", {"XAF", "XOF"}),
            ("Rp 100", {"IDR"}),
            ("S/. 100", {"PEN"}),
            ("S/.100", {"PEN"}),
            ("Kč. 100", {"CZK"}),
            ("100 ZŁ", {"PLN"}),
            ("100 р.", {"RUB"}),
            ("100円", {"JPY"}),
            ("￥100", {"CNY", "JPY"}),
            ("100 ر.س.\u200f", {"SAR"}),
        ],
    )
    def test_reads(self, value, codes):
        assert read(value) == (100, codes)

    @pytest.mark.parametrize(
        "symbol, codes",
        [
            ("SR", {"SAR", "SCR"}),
            ("LE", {"EGP", "SLE"}),
            ("P", {"PHP", "BWP"}),
            ("Dhs", {"AED", "MAD"}),
            ("Tk", {"BDT"}),
            ("AR$", {"ARS"}),
            ("BB$", {"BBD"}),
            ("BN$", {"BND"}),
            ("CL$", {"CLP"}),
            ("CO$", {"COP"}),
            ("CU$", {"CUP"}),
            ("DO$", {"DOP"}),
            ("GY$", {"GYD"}),
            ("SB$", {"SBD"}),
            ("SR$", {"SRD"}),
            ("UY$", {"UYU"}),
        ],
    )
    def test_a_symbol_means_exactly_these_currencies(self, symbol, codes):
        assert read(f"{symbol} 100") == (100, codes)
        assert read(f"{symbol}100") == (100, codes)
        for code in codes:
            assert CurrencyComparator().compare(f"{symbol} 100", f"{code} 100") == 1.0
        assert CurrencyComparator().compare(f"{symbol} 100", "EUR 100") == 0.0

    def test_p_counts_only_before_the_number(self):
        assert read("100 P") is None

    @pytest.mark.parametrize("value, amount", [("Rs.75", 75), ("Rs. .75", "0.75")])
    def test_the_dot_of_an_abbreviation_is_no_decimal_point(self, value, amount):
        assert read(value)[0] == Decimal(amount)

    @pytest.mark.parametrize(
        "value",
        [
            "Total: $100",
            "$100 net",
            "100 pcs",
            "$5M",
            "$5K",
            "5K",
            "5 M",
            "$5 million",
            "$100 EUR",
            "€100 USD",
            "$100/month",
            "100%",
        ],
    )
    def test_other_text_beside_the_amount_is_refused(self, value):
        assert read(value) is None

    def test_every_symbol_in_the_table_reads(self):
        """Each symbol before 100, and in any case and with a dot if it has more
        than one character, is one of its currency's symbols."""
        read_symbols = 0
        for code, symbols in currency._SYMBOLS_BY_CODE.items():
            for symbol in symbols.split():
                forms = {symbol}
                if len(symbol) > 1:
                    forms |= {symbol + ".", symbol.upper(), symbol.lower()}
                for form in forms:
                    money = read(f"{form} 100")
                    assert money is not None, (code, form)
                    assert money[0] == 100
                    assert code in money[1], (code, form)
                    read_symbols += 1
        assert read_symbols > 500

    def test_reads_every_symbol_that_numeric_comparator_knows(self):
        for symbol in _CURRENCY_SYMBOLS:
            assert read(f"{symbol} 1,250.00")[0] == 1250, symbol
            assert read(f"{symbol}1,250.00")[0] == 1250, symbol
            assert read(f"(1,250.00) {symbol}")[0] == -1250, symbol

    def test_every_code_reads(self):
        for code in _CURRENCY_CODES:
            assert read(f"{code} 1,250.00") == (1250, {code})
            assert read(f"-1.250,00 {code.lower()}") == (-1250, {code})


class TestInAModel:
    @staticmethod
    def check(model):
        truth = model(total="1.250 €")
        assert truth.compare_with(model(total="EUR 1250"))["overall_score"] == 1.0
        assert truth.compare_with(model(total="$1250"))["overall_score"] == 0.0
        # Needs the decimal_separator setting.
        assert truth.compare_with(model(total="1,25 €"))["overall_score"] == 0.0

    def test_survives_json_schema_export_and_reimport(self):
        class Invoice(StructuredModel):
            total: str = ComparableField(
                comparator=CurrencyComparator(decimal_separator=",")
            )

        self.check(Invoice)
        self.check(StructuredModel.from_json_schema(Invoice.to_json_schema()))

    def test_named_in_a_model_config(self):
        self.check(
            StructuredModel.model_from_json(
                {
                    "model_name": "Invoice",
                    "fields": {
                        "total": {
                            "type": "str",
                            "comparator": "CurrencyComparator",
                            "comparator_config": {"decimal_separator": ","},
                        }
                    },
                }
            )
        )

    def test_config_holds_only_changed_settings(self):
        assert CurrencyComparator().config is None
        settings = {
            "relative_tolerance": 0.1,
            "absolute_tolerance": 0.01,
            "decimal_separator": ",",
        }
        assert CurrencyComparator(**settings).config == settings


def test_numeric_comparator_still_ignores_the_currency():
    numeric = NumericComparator()
    assert numeric.compare("$1,250.00", "€1,250.00") == 1.0
    assert numeric.compare("$1,250.00", "1250.00") == 1.0


@pytest.mark.parametrize(
    "value",
    ["1" * 4_000, "1," * 10_000 + "x", " " * 20_000 + "x", "$ " * 10_000, "(" * 20_000],
    ids=["digits", "groups", "spaces", "symbols", "parentheses"],
)
def test_a_long_value_is_read_quickly(value):
    start = time.perf_counter()
    CurrencyComparator().compare(value, "$1")
    assert time.perf_counter() - start < 1
