"""Tests for scripts/prepare_release.py."""
import importlib.util
from pathlib import Path

import pytest

# scripts/ is not a package; load the module directly by path.
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_release.py"
_spec = importlib.util.spec_from_file_location("prepare_release", _SCRIPT)
prepare_release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare_release)

PYPROJECT = '[project]\nname = "x"\nversion = "1.0.0"\n\n[tool.mypy]\npython_version = "3.11"\n'
CHANGELOG = "# Changelog\n\n## Unreleased\n\n* New: A\n\n## 1.0.0 (2026-01-01)\n\n* Old\n"


def test_sets_the_version_and_names_the_section():
    pyproject, changelog = prepare_release.prepare(PYPROJECT, CHANGELOG, "1.1.0b1", "2026-02-02")
    assert pyproject == PYPROJECT.replace("1.0.0", "1.1.0b1")
    assert changelog == CHANGELOG.replace("## Unreleased", "## 1.1.0b1 (2026-02-02)")


@pytest.mark.parametrize(
    ("changelog", "version"),
    [
        (CHANGELOG, "v1.1.0"),  # not a version
        (CHANGELOG, "1.0.0"),  # released
        (CHANGELOG.replace("* New: A\n", ""), "1.1.0"),  # no entries
        ("# Changelog\n", "1.1.0"),  # no section
    ],
)
def test_refuses(changelog, version):
    with pytest.raises(SystemExit):
        prepare_release.prepare(PYPROJECT, changelog, version, "2026-02-02")


def test_the_version_of_this_package_is_found():
    text = (_SCRIPT.parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    pyproject, _ = prepare_release.prepare(text, CHANGELOG, "99.0.0", "2026-02-02")
    assert 'version = "99.0.0"' in pyproject
