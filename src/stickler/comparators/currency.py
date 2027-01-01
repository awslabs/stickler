"""Currency amount comparison comparator."""

import re
import unicodedata
from decimal import Decimal
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional

from stickler.comparators.base import BaseComparator
from stickler.comparators.numeric import (
    _ALL_COMMAS,
    _ARABIC_DECIMAL_POINT,
    _CLOSE_PARENS,
    _COMMAS,
    _CURRENCY_CODES,
    _MINUS_SIGNS,
    _OPEN_PARENS,
    _POINTS,
    _SCIENTIFIC_NUMBER,
    NumericComparator,
    _digit_script,
    _ends_word,
    _is_grouped,
    _prepare,
)

# The symbols each currency is written with, as CLDR lists them over all its
# locales (the data of Babel 2.19), plus a few in common use that it does not list, such as "SFr", "RMB",
# "TL" and "TT$".
# Format characters, spaces and a final dot are left out, as ``_symbol_key`` does.
# Some currencies are no longer legal tender, such as the HRK of older invoices.
_SYMBOLS_BY_CODE = {
    "AED": "د.إ",
    "AFN": "؋",
    "ALL": "Lekë",
    "AMD": "֏",
    "ANG": "NAf",
    "AOA": "Kz",
    "ARS": "$ $AR AR$",
    "ATS": "öS",
    "AUD": "$ $A A$ $AU AU$ AUD$",
    "AWG": "Afl",
    "AZN": "₼",
    "BAM": "KM КМ",
    "BBD": "$ Bds$ BB$",
    "BDT": "৳",
    "BEF": "FB",
    "BGN": "лв",
    "BHD": "د.ب",
    "BIF": "FBu",
    "BMD": "$ $BM BM$",
    "BND": "$ $BN BN$",
    "BOB": "Bs",
    "BRL": "R$ BR$",
    "BSD": "$ BS$",
    "BTN": "Nu",
    "BWP": "P",
    "BYN": "Br",
    "BZD": "$ $BZ BZ$",
    "CAD": "$ C$ $CA CA$ KA$ CAD$",
    "CDF": "FC",
    "CHF": "Fr SFr",
    "CLP": "$ $CL CL$",
    "CNY": "¥ 元 圆 圓 CN¥ RMB ¥CN",
    "COP": "$ $CO CO$",
    "CRC": "₡",
    "CSK": "Kčs",
    "CUP": "$ ₱ CU$",
    "CZK": "Kč Кч",
    "DJF": "Fdj",
    "DKK": "kr Dkr",
    "DOP": "$ RD$ DO$",
    "DZD": "DA د.ج",
    "EGP": "£ E£ EG£ ج.م",
    "ERN": "Nfk",
    "ETB": "Br ብር",
    "EUR": "€",
    "FIM": "mk",
    "FJD": "$ $FJ FJ$",
    "FKP": "£ £FK",
    "GBP": "£ GB£ UK£ £GB",
    "GEL": "₾",
    "GHS": "₵ GH₵",
    "GIP": "£ £GI",
    "GMD": "D",
    "GNF": "FG",
    "GRD": "Δρχ",
    "GTQ": "Q",
    "GYD": "$ GY$",
    "HKD": "$ $HK HK$",
    "HNL": "L",
    "HRK": "kn",
    "HTG": "G",
    "HUF": "Ft",
    "IDR": "Rp",
    "ILP": "ל״י",
    "ILS": "₪ NIS",
    "INR": "₹ Rs",
    "IQD": "د.ع",
    "IRR": "ر.إ ریال",
    "ISK": "kr Ikr",
    "JMD": "$ JM$",
    "JOD": "د.أ",
    "JPY": "¥ 円 JP¥",
    "KES": "Ksh",
    "KGS": "сом",
    "KHR": "៛",
    "KMF": "CF",
    "KRW": "₩ 원 KR₩",
    "KWD": "د.ك",
    "KYD": "$ KY$",
    "KZT": "₸",
    "LAK": "₭",
    "LBP": "£ L£ £LB ل.ل",
    "LKR": "Rs රු",
    "LRD": "$",
    "LSL": "M ЛСЛ",
    "LVL": "Ls",
    "LYD": "د.ل",
    "MAD": "د.م",
    "MDL": "L lei leu",
    "MGA": "Ar",
    "MKD": "den ден",
    "MMK": "K",
    "MNT": "₮",
    "MOP": "$ MOP$",
    "MRU": "UM أ.م",
    "MUR": "Rs",
    "MVR": "ރ Rf",
    "MWK": "MK",
    "MXN": "$ $MX MX$",
    "MYR": "RM",
    "MZN": "MTn",
    "NAD": "$ $NA",
    "NGN": "₦",
    "NIO": "C$",
    "NOK": "kr Nkr",
    "NPR": "₨ नेरू",
    "NZD": "$ $NZ NZ$ NZD$",
    "OMR": "ر.ع",
    "PAB": "B/",
    "PEN": "S/",
    "PGK": "K",
    "PHP": "₱",
    "PKR": "ر Rs",
    "PLN": "zł зл",
    "PTE": "Esc Vẽj",
    "PYG": "₲ Gs",
    "QAR": "ر.ق",
    "RON": "lei leu",
    "RSD": "din дин",
    "RUB": "р ₽ руб",
    "RWF": "RF",
    "SAR": "ر.س",
    "SBD": "$ $SB SI$ SB$",
    "SCR": "Rs SR",
    "SDD": "د.س",
    "SDG": "ج.س",
    "SEK": "kr",
    "SGD": "$ S$ $SG",
    "SHP": "£",
    "SLE": "Le",
    "SOS": "S",
    "SRD": "$ $SR SR$",
    "SSP": "£",
    "STN": "Db",
    "SYP": "£ LS ل.س",
    "SZL": "E",
    "THB": "฿ TH฿",
    "TMT": "ТМТ",
    "TND": "DT د.ت",
    "TOP": "T$",
    "TRY": "₺ Тл TL",
    "TTD": "$ $TT TT$",
    "TWD": "$ NT$",
    "TZS": "TSh",
    "UAH": "₴",
    "UAK": "крб",
    "UGX": "USh",
    "USD": "$ $US US$ щ.д USD$",
    "UYU": "$ $UY UY$",
    "UYW": "UP",
    "UZS": "сўм soʻm",
    "VES": "Bs Bs.S",
    "VND": "₫",
    "VUV": "VT",
    "WST": "$ $WS WS$",
    "XAF": "FCFA",
    "XCD": "$ $EC EC$",
    "XCG": "ƒ Cf Cg Kg ANG",
    "XEU": "ECU",
    "XOF": "FCFA සිෆ්එ فرانکCFA",
    "XPF": "CFP CFPF FCFP",
    "YER": "ر.ي",
    "ZAR": "R",
    "ZMW": "K ZK",
    "ZWG": "ZiG",
}


def _symbol_key(word: str) -> str:
    """How a symbol is looked up: without spaces or a final dot, and in any case
    unless it is one character ("F CFA", "Rs.", "KR")."""
    key = "".join(unicodedata.normalize("NFKC", word).split()).rstrip(".")
    return key if len(key) == 1 else key.casefold()


def _codes_by_symbol() -> Dict[str, FrozenSet[str]]:
    codes: Dict[str, set] = {}
    for code, symbols in _SYMBOLS_BY_CODE.items():
        for symbol in symbols.split():
            codes.setdefault(_symbol_key(symbol), set()).add(code)
    return {symbol: frozenset(shared) for symbol, shared in codes.items()}


_CODES_BY_SYMBOL = _codes_by_symbol()
_CODE = re.compile("[A-Z]{3}")

# Every separator becomes one of these four. A point or a comma may be the decimal
# separator or a thousands separator. A space or an apostrophe is only the latter.
_SEPARATORS = {
    **dict.fromkeys(_POINTS, "."),
    **dict.fromkeys(_COMMAS, ","),
    **dict.fromkeys(" \u00a0\u2007\u2009\u202f", " "),
    **dict.fromkeys("'\u2019", "'"),
}
# U+066B is always a decimal point, U+066C and U+2E41 always a thousands separator.
_DECIMAL = _ARABIC_DECIMAL_POINT
_THOUSANDS = "\u066c"
_TO_ASCII = str.maketrans(
    {
        **_SEPARATORS,
        **dict.fromkeys(set(_ALL_COMMAS) - set(_COMMAS), _THOUSANDS),
        **dict.fromkeys(_MINUS_SIGNS, "-"),
        **dict.fromkeys(_OPEN_PARENS, "("),
        **dict.fromkeys(_CLOSE_PARENS, ")"),
    }
)
_DIGITS = re.compile(rf"[0-9]+(?:[.,' {_DECIMAL}{_THOUSANDS}][0-9]+)*")
_GROUPED = re.compile("[1-9][0-9]{0,2}(?:[^0-9][0-9]{3})+")


class _Money(NamedTuple):
    """An amount, and the currencies its symbol may mean (None without one)."""

    amount: Decimal
    currencies: Optional[FrozenSet[str]]


def _currencies(word: str, before: bool) -> FrozenSet[str]:
    """The currencies one symbol or code may mean, or none for another word.

    Three capital letters that are no symbol are a code even if ``_CURRENCY_CODES``
    lacks it, such as the old "DEM". A symbol of one Latin letter counts only before the number: after it,
    "5K" and "5 M" are five thousand and five million."""
    if word.upper() in _CURRENCY_CODES:
        return frozenset({word.upper()})
    key = _symbol_key(word)
    if not before and len(key) == 1 and key.isascii() and key.isalpha():
        return frozenset()
    if key in _CODES_BY_SYMBOL:
        return _CODES_BY_SYMBOL[key]
    return frozenset({word} if _CODE.fullmatch(word) else ())


def _read_number(digits: str, decimal_separator: str) -> Optional[Decimal]:
    """Read digits and separators, or None when they are not one number.

    The last separator is the decimal separator when it stands once and another
    kind comes before it ("1.250,00"), or when the digits around it are no group
    of thousands ("1250.5", "0.250"). ``decimal_separator`` settles a point or a
    comma that could be either ("1.250")."""
    marks = re.sub("[0-9]", "", digits)
    if not marks:
        return Decimal(digits)
    kinds = set(marks)
    last = marks[-1]
    integer, _, fraction = digits.rpartition(last)
    if last == _DECIMAL:
        is_decimal = digits.count(last) == 1
    elif last not in ".," or digits.count(last) > 1:
        is_decimal = False
    elif len(kinds) > 1:
        is_decimal = True
    else:
        is_decimal = last == decimal_separator or not _GROUPED.fullmatch(digits)
    if not is_decimal:
        integer, fraction = digits, ""
    separators = set(re.sub("[0-9]", "", integer))
    if separators and not (
        len(separators) == 1
        and _DECIMAL not in separators
        and (
            _GROUPED.fullmatch(integer)
            or (separators == {","} and _is_grouped(integer))
        )
    ):
        return None
    return Decimal(re.sub("[^0-9]", "", integer) + "." + fraction)


def _read_text(value: str, decimal_separator: str) -> Optional[_Money]:
    """Read a string that holds one amount and at most a sign, accounting
    parentheses and its currency, or None for any other string."""
    text = _prepare(value).strip()
    if _SCIENTIFIC_NUMBER.fullmatch(text):
        return _Money(Decimal(text.translate(_TO_ASCII)), None)
    scripts = {_digit_script(char) for char in text if char.isdecimal()}
    if len(scripts) != 1:
        return None
    text = "".join(
        str(unicodedata.decimal(char)) if char.isdecimal() else char for char in text
    ).translate(_TO_ASCII)

    # The digits of a second number end up in ``after`` and are no currency.
    start, end = _DIGITS.search(text).span()
    before, digits, after = text[:start], text[start:end], text[end:]
    # A point or comma right before the digits is a decimal separator (".75"),
    # unless it ends an abbreviation ("Rs.75", "S/.75").
    if before[-1:] and before[-1] in ".," + _DECIMAL:
        if not (_ends_word(before[-2:-1]) or before[-2:-1] == "/"):
            if re.search("[^0-9]", digits):
                return None
            before, digits = before[:-1], "0" + _DECIMAL + digits
    if after == "." or after.startswith(". "):
        after = after[1:]

    pieces = [(before, True), (after, False)]
    wrapped = "(" in text or ")" in text
    if wrapped:
        if (before.count("("), before.count(")")) != (1, 0) or (
            after.count("("),
            after.count(")"),
        ) != (0, 1):
            return None
        pieces = [(piece, True) for piece in before.split("(")]
        pieces += [(piece, False) for piece in after.split(")")]

    signs = ""
    found: List[FrozenSet[str]] = []
    for piece, is_before in pieces:
        piece = piece.strip()
        if is_before and piece[:1] in ("-", "+"):
            signs, piece = signs + piece[0], piece[1:]
        if is_before and piece[-1:] in ("-", "+"):
            signs, piece = signs + piece[-1], piece[:-1]
        if not piece:
            continue
        # "F CFA" is one symbol, "US$ 100 USD" and "USD $100" name it twice.
        whole = _currencies(piece, is_before)
        found += (
            [whole] if whole else [_currencies(w, is_before) for w in piece.split()]
        )
    if len(signs) > 1:
        return None
    currencies = frozenset.intersection(*found) if found else None
    if currencies is not None and not currencies:
        return None

    number = _read_number(digits, decimal_separator)
    if number is None:
        return None
    if wrapped or signs == "-":
        number = number.copy_negate()
    return _Money(number, currencies)


class CurrencyComparator(BaseComparator):
    """Comparator for an amount of money: the amount and the currency must match.

    A currency is an ISO 4217 code or a symbol, before or after the amount. Two
    values match when their amounts are equal within the tolerance and their
    currencies can be the same one:

    - Two different currencies score 0.0, and so does a currency against none:
      ``"$1,250.00"`` matches neither ``"€1,250.00"`` nor ``"1250.00"``.
    - A symbol that several currencies share matches any of them: ``"$100"``
      matches ``"100 CAD"`` and ``"100 USD"``.
    - Nothing is converted between currencies.

    Amounts read the way they are printed in different countries: ``"1,250.00"``,
    ``"1.250,00"``, ``"1 250,00"``, ``"1'250.00"`` and ``"12,50,000.00"``, with the
    digits of any script. ``decimal_separator`` settles a point or a comma that
    could mean either, as in ``"1.250"``. A minus sign before the number or the
    currency marks a negative, as do accounting parentheses with the currency
    inside or outside them.

    Any other text beside the amount, such as a label, a second number or the "M"
    of ``"$5M"``, makes the value unreadable. A readable value never matches an
    unreadable one. Two unreadable strings match only when they are the same text,
    as for ``PhoneComparator``.

    Example:
        ```python
        comparator = CurrencyComparator()
        comparator.compare("$1,250.00", "USD 1250")     # 1.0
        comparator.compare("1.250,00 €", "EUR 1250")    # 1.0
        comparator.compare("$100", "100 CAD")           # 1.0
        comparator.compare("$1,250.00", "€1,250.00")    # 0.0
        comparator.compare("$1,250.00", "1250.00")      # 0.0
        comparator.compare("($100)", "-$100")           # 1.0

        # "1.250" is 1.25 by default, and 1250 with a decimal comma
        german = CurrencyComparator(decimal_separator=",")
        german.compare("1.250 €", "1250 EUR")           # 1.0
        ```
    """

    DEFAULT_THRESHOLD = 1.0

    def __init__(
        self,
        threshold: Optional[float] = None,
        relative_tolerance: float = 0.0,
        absolute_tolerance: float = 0.0,
        decimal_separator: str = ".",
    ):
        """Initialize the comparator.

        Args:
            threshold: Similarity threshold (default 1.0)
            relative_tolerance: Relative tolerance for the amount (default 0.0)
            absolute_tolerance: Absolute tolerance for the amount (default 0.0)
            decimal_separator: "." or ",", the reading of a value that could mean
                either, such as "1.250" (default ".")

        Raises:
            ValueError: If ``decimal_separator`` is not "." or ",".
        """
        super().__init__(threshold=threshold)
        if decimal_separator not in (".", ","):
            raise ValueError(
                f"decimal_separator must be '.' or ',', not {decimal_separator!r}"
            )
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance
        self.decimal_separator = decimal_separator
        self._amounts = NumericComparator(
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )

    @property
    def config(self) -> Optional[Dict[str, Any]]:
        """Return the settings that differ from the defaults, for serialization."""
        config: Dict[str, Any] = {}
        if self.relative_tolerance != 0.0:
            config["relative_tolerance"] = self.relative_tolerance
        if self.absolute_tolerance != 0.0:
            config["absolute_tolerance"] = self.absolute_tolerance
        if self.decimal_separator != ".":
            config["decimal_separator"] = self.decimal_separator
        return config or None

    def _compare(self, str1: Any, str2: Any) -> float:
        """Compare two amounts of money.

        Args:
            str1: First value
            str2: Second value

        Returns:
            1.0 if amount and currency match, 0.0 otherwise
        """
        first, second = self._read(str1), self._read(str2)
        if first is None and second is None:
            both_text = isinstance(str1, str) and isinstance(str2, str)
            return 1.0 if both_text and str1.strip() == str2.strip() else 0.0
        if first is None or second is None:
            return 0.0
        if (first.currencies is None) != (second.currencies is None):
            return 0.0
        if first.currencies and not first.currencies & second.currencies:
            return 0.0
        return self._amounts._score(first.amount, second.amount)

    def _read(self, value: Any) -> Optional[_Money]:
        """Read a string or a number, which has no currency."""
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float, Decimal)):
            return _Money(Decimal(str(value)), None)
        return _read_text(str(value), self.decimal_separator)
