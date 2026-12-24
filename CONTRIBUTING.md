# Contributing to raven-toolbox

User documentation lives on [raven-docs](https://github.com/CompMetEng/raven-docs),
which covers both this package and MATLAB RAVEN. This file is for working on the
package itself.

## Development setup

```bash
pip install -e ".[dev,excel]"
```

Three checks run in CI, and all three run locally the same way:

```bash
ruff check .                                          # lint, pinned to 0.15.15
mypy                                                  # types
pytest -v --durations=20 --timeout=300 --timeout-method=thread
```

`ruff` is pinned to an exact version so a lint failure is never a version
difference. Line length is 100 and the target is Python 3.11.

A separate nightly workflow runs the parity suite in `tests/parity/` against a
checkout of MATLAB RAVEN, comparing the two implementations on the same inputs.
It is slower than the rest and is not part of the per-push CI.

## Documentation

Prose documentation for users belongs on raven-docs, not here. Function-level
documentation belongs in the docstrings: raven-docs generates its API reference
from them at build time, so a docstring edit reaches the site without anything
being copied across.

Write new and changed public docstrings in NumPy style (Parameters, Returns and, where
useful, Examples sections). Many existing docstrings are still prose.

## Publishing the assets

The maintainers publish the KEGG assets and the binary bundles. [Update the KEGG assets](https://raven-docs.readthedocs.io/en/latest/installation/updating-kegg-assets.html) and [Update the binary bundles](https://raven-docs.readthedocs.io/en/latest/installation/updating-binaries.html) on raven-docs describe the procedures, and the scripts they use are in `scripts/`.

## Make a new release

Every pull request to `develop` that users notice adds an entry to the section `## Unreleased` at the top of `CHANGELOG.md`, and adds that section when it is missing. The section becomes the text of the next release.

1. Start the workflow [Prepare release](https://github.com/CompMetEng/raven-toolbox/actions/workflows/prepare-release.yml) with the version, for example `3.1.0`. It creates the branch `release/<version>` from `develop`, sets `version` in `pyproject.toml` and names the section `Unreleased` after the version, with the date. Open the pull request to `develop` with the link in the run summary, check it and merge it. `python scripts/prepare_release.py <version>` makes the same changes in a checkout.
2. Open a pull request from `develop` to `main` and merge it with *Create a merge commit*.
3. Tag the merge commit `v<version>`, for example `v3.0.0`, and push the tag. The workflow [Release](https://github.com/CompMetEng/raven-toolbox/actions/workflows/release.yml) then builds the package, publishes it on PyPI and creates the GitHub release. It stops when the tag and the version differ, or when the changelog has no section for the version. It can be started by hand for an existing tag.
4. The same workflow attaches the full package to the release and, except for a pre-release, makes a new version of the [Zenodo record](https://doi.org/10.5281/zenodo.25582446). The repository variable `ZENODO_RECORD` holds the number of the record; without it, nothing is uploaded. The upload runs the workflow [zenodo.yml](https://github.com/CompMetEng/RAVEN/blob/main/.github/workflows/zenodo.yml) on the `main` branch of RAVEN.
