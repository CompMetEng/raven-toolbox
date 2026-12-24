#!/usr/bin/env python3
"""Set the version of a release in ``pyproject.toml`` and name the changelog section after it.

    python scripts/prepare_release.py 3.1.0

The section ``Unreleased`` of ``CHANGELOG.md`` becomes ``<version> (<date>)``. Both files are read from and
written to the current folder.
"""

import argparse
import datetime
import re
from pathlib import Path


def prepare(pyproject: str, changelog: str, version: str, date: str) -> tuple[str, str]:
    """Return the text of ``pyproject.toml`` and ``CHANGELOG.md`` for the release ``version``."""
    if not re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", version):
        raise SystemExit(f"{version} is not a version such as 3.1.0 or 3.1.0b1")
    if re.search(rf"^## {re.escape(version)}(\s|$)", changelog, flags=re.M):
        raise SystemExit(f"CHANGELOG.md already has a section {version}")
    section = re.search(r"^## Unreleased[ \t]*\n(.*?)(?=^## |\Z)", changelog, flags=re.M | re.S)
    if not section or not section[1].strip():
        raise SystemExit("CHANGELOG.md has no section Unreleased with entries")
    pyproject, count = re.subn(r'^version = "[^"]*"$', f'version = "{version}"', pyproject, flags=re.M)
    if count != 1:
        raise SystemExit(f"pyproject.toml has {count} lines with a version, not one")
    start, end = section.span()
    return pyproject, f"{changelog[:start]}## {version} ({date})\n{section[1]}{changelog[end:]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version")
    version = parser.parse_args().version
    files = Path("pyproject.toml"), Path("CHANGELOG.md")
    today = datetime.datetime.now(datetime.UTC).date().isoformat()
    texts = prepare(*(file.read_text(encoding="utf-8") for file in files), version, today)
    for file, text in zip(files, texts, strict=True):
        file.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
