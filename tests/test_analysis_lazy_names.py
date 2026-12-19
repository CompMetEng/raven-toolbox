"""The names of ``raven_toolbox.analysis`` are loaded when first used, and no module has the name of a function."""
import importlib
import pkgutil
import subprocess
import sys
import types

import pytest

import raven_toolbox.analysis as analysis


@pytest.mark.parametrize("name", analysis.__all__)
def test_every_public_name_resolves(name):
    value = getattr(analysis, name)
    assert value is not None and not isinstance(value, types.ModuleType)
    assert name in dir(analysis)


def test_the_listed_names_and_the_loader_agree():
    assert set(analysis.__all__) == set(analysis._LAZY)


def test_an_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        analysis.no_such_name  # noqa: B018


def test_no_submodule_has_the_name_of_a_public_function():
    modules = {m.name for m in pkgutil.iter_modules(analysis.__path__)}
    functions = {n for n in analysis.__all__ if callable(getattr(analysis, n)) and n[0].islower()}
    assert not modules & functions


def test_the_names_come_from_the_submodules_in_any_import_order():
    for module in ("flux_scanning", "flux_comparison", "flux_path"):
        mod = importlib.import_module(f"raven_toolbox.analysis.{module}")
        for name in [n for n, m in analysis._LAZY.items() if m == mod.__name__]:
            assert getattr(analysis, name) is getattr(mod, name)


def test_importing_the_package_does_not_import_the_analyses():
    code = (
        "import sys, raven_toolbox.analysis as a; "
        "print(any(m.startswith('raven_toolbox.analysis.') and not m.startswith('raven_toolbox.analysis._') "
        "for m in sys.modules), 'cobra' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "False"]
