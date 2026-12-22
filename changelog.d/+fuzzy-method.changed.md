**`FuzzyComparator` raises `ValueError` for an unknown or non-string
`method`.** Upgrade note: a config with a typo in `method` now fails to load.
An unknown string used to score as `ratio`, but the Comparators guide's
`method` row lists the only four: `ratio`, `partial_ratio`,
`token_sort_ratio` and `token_set_ratio`. Python and config values must use
one of them.
