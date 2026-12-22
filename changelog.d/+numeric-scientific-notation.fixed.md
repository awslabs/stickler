**`NumericComparator` reads a number in scientific notation.** Upgrade note:
scores move for values in scientific notation: `"1.5e3"` against `"1500"`
goes from 0.0 to 1.0, and against `"1.53"` from 1.0 to 0.0. The `E` was
dropped with the other non-numeric characters, so
`Decimal("1500.00").normalize()` (`"1.5E+3"` as text) read as 1.53 and
`Decimal("0.00000050")` (`"5.0E-7"`) as no number: `evaluate()` scored a
`Decimal` field holding 0.00000050 as 0.0 against itself. A value that is
exactly a number in scientific notation, with an exponent of at most five
digits, now reads as that number. This includes strings: `"1.5e3"` reads
1500, where it read 1.53.
