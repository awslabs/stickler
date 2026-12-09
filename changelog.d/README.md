# Changelog entries

A pull request that changes something a user can observe adds one file here,
instead of editing `CHANGELOG.md`. Two pull requests never write the same file,
so they never conflict on the changelog. When a release is cut, towncrier builds
these files into the new version's section of `CHANGELOG.md` and deletes them
([RELEASING.md](../RELEASING.md), step 2).

[RELEASING.md](../RELEASING.md#what-belongs-in-the-changelog) says which changes
need an entry.

## Naming

Name the file `<issue>.<type>.md`, for example `704.fixed.md`. The release adds
the issue link, so don't write it in the text.

- A second entry for the same issue and type takes a number:
  `704.fixed.1.md`.
- A change with no issue starts with `+` and a short name:
  `+scipy-extra.changed.md`. It gets no link.

| Type | Section in `CHANGELOG.md` |
|---|---|
| `added` | Added |
| `changed` | Changed |
| `deprecated` | Deprecated |
| `removed` | Removed |
| `fixed` | Fixed |
| `security` | Security |
| `performance` | Performance |
| `documentation` | Documentation |

CI checks every file name here, because towncrier refuses to build a release
while any name is wrong.

## Writing one

Write the entry as it should read in the changelog, wrapped at about 80 columns,
with no leading `- ` and no indent. The release turns it into a bullet. The
wording rules are the ones the changelog has always had: lead with a summary,
and use the fixed phrases `Upgrade note:` and `This is a breaking change:` where
they apply ([RELEASING.md](../RELEASING.md), "Labelling it").

For example, `578.fixed.md`:

```markdown
**The HTML report's static non-matches table renders a missing, `None`,
NaN or infinite value as an empty cell.** It printed `None`, `nan` or
`inf`, while the per-document view showed the same value as an empty cell.
```

To see how the next release's section will read:

```bash
uvx --exclude-newer "7 days" towncrier==26.9.0 build --draft --version X.Y.Z
```

`template.md.jinja` renders each section in the style of the sections written
by hand. `[tool.towncrier]` in `pyproject.toml` holds the rest of the settings.
