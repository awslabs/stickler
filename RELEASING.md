# Releasing Stickler

How to ship a new version of `stickler-eval` to PyPI. The whole process takes
about 30 minutes plus CI time.

**Flow:** version bump on `dev` → release PR (`dev` → `main`) → squash merge →
GitHub Release with tag → automated PyPI publish.

## Prerequisites

- Maintainer access to `awslabs/stickler` (push to `dev`, merge to `main`,
  create Releases)
- CI green on `dev` — do not release on a red build
- [`gh` CLI](https://cli.github.com/) authenticated

## 1. Decide the version

Semantic versioning, judged by *content since the last release*
(`git log --oneline origin/main..origin/dev` or the
[compare view](https://github.com/awslabs/stickler/compare/main...dev)):

| Bump | When |
|------|------|
| **patch** (X.Y.Z → X.Y.Z+1) | Fixes, dependency bumps and docs. No new public API and no breaking change |
| **minor** (X.Y.Z → X.Y+1.0) | New features, and breaking changes that an earlier release announced |
| **major** (X.Y.Z → X+1.0.0) | A breaking change no earlier release could announce, or a redesign of the public API |

### What counts as a breaking change

A change is breaking when code or config written to the docs has to change to
keep working:

- A public name, parameter or result field is removed or renamed, or its type
  changes.
- A parameter's default changes.
- Input the docs accept is now rejected, including input they accepted with a
  warning.
- A documented output format changes (the results JSONL, report data,
  exports).

These are not breaking, even when scores, counts or tests change:

- Behaviour that contradicted the docs now matches them.
- Input the docs never allowed, such as an out-of-range threshold or a
  misspelled or misplaced key, now raises instead of being ignored or misread.
- New warnings, private code, and test changes.

When the code and the docs disagree, the docs decide which side is the bug. If
the docs are unclear, fix them first. A PR that relies on "the docs never
allowed it" cites the docs line that made the input invalid, in the PR and in
its CHANGELOG entry, so a reviewer can check the call.

**Shipping one.** Announce a breaking change before making it: one release
warns, naming the release that will change, and a later minor release makes
the change. A patch release never carries a breaking change, so one that is
ready between minor releases waits for the next.

**Labelling it.** Two fixed phrases in a CHANGELOG entry let readers find what
an upgrade can affect:

- `This is a breaking change:` follows the entry's summary when the change is
  breaking under the rule above, and says what to change.
- `Upgrade note:` marks a change that isn't breaking but can still surprise an
  upgrade: it moves scores or counts, or turns input the docs never allowed
  into an error, so a config with a typo can fail to load.

The release PR's Version line says whether the release is breaking, and the
GitHub Release lists breaking changes and upgrade notes before anything else.

Check for unmerged dependabot security PRs first — consider merging them so
they ride the same release.

## 2. Bump the version on `dev`

The bump commit goes directly on `dev`, not a feature branch, so it lands
inside the release squash.

```bash
git checkout dev && git pull origin dev --ff-only
```

Edit **all three** files (they must always match):

- `pyproject.toml` → `version = "X.Y.Z"`
- `src/stickler/__init__.py` → `__version__ = "X.Y.Z"`
- `uv.lock` → the `version` line in the `name = "stickler-eval"` entry

The lockfile records this package's own version, not just its dependencies, so
leaving it behind fails CI: `uv lock --check` reports "the lockfile needs to be
updated", and every workflow runs `uv sync --frozen`.

Patch that one line **by hand**. Do not run `uv lock` to pick it up: in this
repo it also rewrites `exclude-newer` to `0001-01-01` and strips platform
markers from the CUDA and nvidia entries. See
[AGENTS.md](./AGENTS.md#dependencies-and-uvlock).

```bash
uv lock --check          # must pass before committing
git add pyproject.toml src/stickler/__init__.py uv.lock
git commit -m "chore: bump version to X.Y.Z for release"
git push origin dev
```

In the same commit, build the `## [X.Y.Z] - YYYY-MM-DD` section of
`CHANGELOG.md` from the entry files in `changelog.d/`:

```bash
uvx --exclude-newer "7 days" towncrier==26.9.0 build --draft --version X.Y.Z   # preview
uvx --exclude-newer "7 days" towncrier==26.9.0 build --yes --version X.Y.Z
git add CHANGELOG.md changelog.d
```

Three parts, and the last two are easy to miss:

1. **Build the section.** towncrier writes it under the
   `<!-- towncrier release notes start -->` marker, below `## [Unreleased]`,
   and deletes the entry files. First check that `## [Unreleased]` holds only
   its pointer: the `Changelog` check reports an entry left there, but isn't
   required on `dev`. Move one to its own file in `changelog.d/`.
2. **Leave `## [Unreleased]` and its pointer to `changelog.d/` in place**, for
   the next cycle.
3. **Add the link definition** at the bottom of the file, and retarget
   `[Unreleased]`:

   ```
   [Unreleased]: https://github.com/awslabs/stickler/compare/vX.Y.Z...dev
   [X.Y.Z]: https://github.com/awslabs/stickler/compare/vPREV...vX.Y.Z
   ```

   Every version heading resolves through that block. Skip it and the new heading
   renders on GitHub as literal bracketed text, uniquely among all releases, in
   notes that are then permanent. Cutting 1.0 missed this step.

The docs-drift guards in
`tests/structured_object_evaluator/test_rollup_node_semantics.py` read the entry
files in `changelog.d/`, so they check each note before it is built. They don't
read built sections, which record what was said at the time.

The `Changelog` check fails a release pull request while any entry file is left
in `changelog.d/`. It isn't a required check on `main`, so GitHub won't block the
merge: don't merge a release while it is red.

Before opening the release PR, confirm the version really is what you think it
is, by path and not just by string:

```bash
uv run python -c "import stickler, inspect; print(inspect.getfile(stickler), stickler.__version__)"
uv lock --check
```

The path matters because a stale install elsewhere on the machine reports its own
version quite happily. See [#342](https://github.com/awslabs/stickler/issues/342).

### What belongs in the changelog

Each entry is one file in `changelog.d/`, named for its issue and type, as its
[README](changelog.d/README.md) describes. A pull request adds the file and
never edits `CHANGELOG.md`, which only a release writes.

Entries are for changes a user can observe. A PR needs one when it changes
behaviour, an exported format, a public signature, a default, or a dependency,
and when it fixes a bug someone could have hit.

Internal refactors with no runtime change do **not** get an entry: dead-code
removal, moving a private helper, renaming something not exported. `git log` is
the record for those. This is the existing convention, made explicit here
because it had been applied by default rather than by decision
([#213](https://github.com/awslabs/stickler/issues/213)).

When in doubt, ask whether a user reading the release notes could act on it. If
not, leave it out.

## 3. Open the release PR

```bash
gh pr create --base main --head dev --title "release(vX.Y.Z): <short summary>"
```

PR body structure (see past releases [#131](https://github.com/awslabs/stickler/pull/131),
[#102](https://github.com/awslabs/stickler/pull/102) for examples):

```markdown
## Summary
- **feat**: <one bullet per feature, with PR refs (#N)>
- **fix**: <one bullet per fix, with PR refs>
- **chore(deps)**: <dependency bumps; name CVEs explicitly>
- **docs**: <doc-only changes>

## Version
`<old>` → `<new>` (<bump-type> — <one-line justification>; breaking or not)

## Test plan
- [ ] CI passes (lint, tests, security)
- [ ] Verify PyPI publish succeeds after tagging vX.Y.Z
```

One bullet per merged PR, grouped by conventional-commit type. Get the PR list
with `gh pr list --state merged --base dev` filtered to PRs merged after the
previous release tag's date.

## 4. Merge

Wait for CI green, get a review if the branch protection requires one, then
**squash and merge** into `main`.

After merging, sync `dev` with `main` (the squash creates a new commit on
`main` that `dev` doesn't have):

```bash
git checkout main && git pull origin main
git checkout dev && git merge main && git push origin dev
```

## 5. Create the GitHub Release

At <https://github.com/awslabs/stickler/releases/new>:

- **Tag**: `vX.Y.Z` (exactly this format — created on publish), target `main`
- **Title**: `vX.Y.Z release`
- **Body**: Highlights paragraph, then `### New Features` / `### Bug Fixes` /
  `### Security & Dependencies` / `### Documentation` / `### What's Changed`
  sections with PR links. Match the style of the
  [v0.5.0 release](https://github.com/awslabs/stickler/releases/tag/v0.5.0).
- Leave "Set as latest release" checked.

> **Careful:** publishing the Release fires the PyPI publish workflow and is
> **not idempotent** — you cannot re-publish the same version. Get the tag
> name right the first time.

## 6. Verify the publish

The `workflow.yml` GitHub Action fires on `release: published`: builds with
`uv build`, publishes to TestPyPI and PyPI via OIDC trusted publishing (no
API tokens involved — publishing rights are tied to the `release` and
`testpypi` GitHub environments).

Watch it at <https://github.com/awslabs/stickler/actions>, then confirm:

```bash
curl -s https://pypi.org/pypi/stickler-eval/json | python3 -c "import sys,json; print(json.load(sys.stdin)['info']['version'])"
uv venv /tmp/stickler-check && VIRTUAL_ENV=/tmp/stickler-check uv pip install stickler-eval==X.Y.Z
/tmp/stickler-check/bin/python -c "import stickler; print(stickler.__version__)"
```

## Troubleshooting

- **Publish workflow failed after the Release was created**: fix the cause,
  then re-run the failed workflow run from the Actions UI (the release event
  is still attached). If the version was partially published to PyPI, you must
  bump to a new patch version — PyPI never allows re-uploading a version.
- **Version mismatch between `pyproject.toml` and `__init__.py`**: fix both to
  the target version in a single commit before releasing.
- **Hotfix without releasing `dev`**: branch from `main`, bump the patch
  version on the hotfix branch, add the fix's entry to `changelog.d/` and build
  it with towncrier (step 2), PR back to `main`, release, then merge `main` into
  `dev`.

## Historical tag quirks

Tags `v.0.1.3` and `v.0.1.4` have a stray dot (legacy inconsistency). All
tags from `v0.1.5` onward follow `vX.Y.Z` — keep it that way.
