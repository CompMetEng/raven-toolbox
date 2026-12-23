"""Tier 1: the lipid conversion agrees with MATLAB RAVEN's ``src/lipids``.

``setLipidComposition`` and ``slimer`` are deterministic, so the two implementations must give
the same model from the same config and pooled model: the same reactions and metabolites, the
same bounds, coefficients, names and formulas.

There are two checks, in opposite directions:

* ``test_*_matches_matlab_oracle`` run the Python functions on the toy fixture in
  ``tests/data/parity/lipids`` and compare with what MATLAB returned, recorded in
  ``oracles/lipids_*.json`` by ``scripts/parity/generate_oracles.m('lipids')``;
* ``test_raven_fixtures_agree`` needs a RAVEN checkout (``$RAVEN_ROOT``) and compares the files
  that RAVEN's own tests use, which were written by this package, with what this package gives
  now. A RAVEN test then compares MATLAB with them, so a change here that RAVEN does not follow
  fails in one of the two places.

A third check runs the same comparison on yeast-GEM and needs the model and its config; see
``tests/parity/README.md``.
"""
from __future__ import annotations

import filecmp
import os
from pathlib import Path

import pytest

from raven_toolbox.comparison import diff_models
from raven_toolbox.io import read_yaml_model
from raven_toolbox.lipids import read_config, set_lipid_composition, slimer

pytestmark = pytest.mark.parity


@pytest.fixture
def lipid_dir(parity_fixture_dir) -> Path:
    return parity_fixture_dir / "lipids"


def _structure(model) -> dict:
    return {
        "rxns": sorted(r.id for r in model.reactions),
        "mets": sorted(m.id for m in model.metabolites),
        "bounds": {r.id: (r.lower_bound, r.upper_bound) for r in model.reactions},
        "names": {r.id: r.name for r in model.reactions},
        "met_names": {m.id: m.name for m in model.metabolites},
        "formulas": {m.id: m.formula or "" for m in model.metabolites},
        "stoichiometry": {
            (r.id, m.id): c for r in model.reactions for m, c in r.metabolites.items()
        },
    }


def _compare(model, expected) -> None:
    ours = _structure(model)
    assert ours["rxns"] == sorted(expected["rxns"])
    assert ours["mets"] == sorted(expected["mets"])
    for rid, lb, ub in zip(expected["rxns"], expected["lb"], expected["ub"], strict=True):
        assert ours["bounds"][rid] == pytest.approx((lb, ub)), f"{rid}: bounds differ"
    for rid, name in zip(expected["rxns"], expected["rxnNames"], strict=True):
        assert ours["names"][rid] == name, f"{rid}: name differs"
    for mid, name, formula in zip(
        expected["mets"], expected["metNames"], expected["metFormulas"], strict=True
    ):
        assert ours["met_names"][mid] == name, f"{mid}: name differs"
        assert ours["formulas"][mid] == formula, f"{mid}: formula differs"
    theirs = {(e["rxn"], e["met"]): e["coefficient"] for e in expected["stoichiometry"]}
    assert ours["stoichiometry"].keys() == theirs.keys(), "different reaction/metabolite pairs"
    for key, coefficient in theirs.items():
        assert ours["stoichiometry"][key] == pytest.approx(coefficient, abs=1e-9), key


def test_composition_matches_matlab_oracle(lipid_dir, oracle):
    expected = oracle("lipids_composition")
    config = read_config(lipid_dir / "config.yml")
    model = set_lipid_composition(read_yaml_model(lipid_dir / "pooled.yml"), config, "HIGH")
    _compare(model, expected)


@pytest.mark.filterwarnings("ignore:the chain abundances")   # the abundances of the small fixture do not balance
def test_slimer_matches_matlab_oracle(lipid_dir, oracle):
    expected = oracle("lipids_slime")
    config = read_config(lipid_dir / "config.yml")
    model = slimer(read_yaml_model(lipid_dir / "pooled.yml"), config, "REF", log=lambda *_: None)
    _compare(model, expected)


def test_raven_fixtures_agree(lipid_dir, raven_root):
    """The fixture copies in RAVEN's tests are this package's inputs and outputs."""
    theirs = raven_root / "tests" / "function_tests" / "test_data" / "lipids"
    if not theirs.is_dir():
        pytest.skip(f"{theirs} does not exist: this RAVEN has no lipid functions yet")

    for name in ("config.yml", "pooled.yml"):
        assert filecmp.cmp(lipid_dir / name, theirs / name, shallow=False), f"{name} differs"
    for name in sorted(p.name for p in (lipid_dir / "lipids").iterdir()):
        assert filecmp.cmp(
            lipid_dir / "lipids" / name, theirs / "lipids" / name, shallow=False
        ), f"lipids/{name} differs"

    config = read_config(lipid_dir / "config.yml")
    composed = set_lipid_composition(read_yaml_model(lipid_dir / "pooled.yml"), config, "HIGH")
    assert not diff_models(composed, read_yaml_model(theirs / "pooled_high.yml")).differences
    built = slimer(read_yaml_model(lipid_dir / "pooled.yml"), config, "REF", log=lambda *_: None)
    assert not diff_models(built, read_yaml_model(theirs / "slime.yml")).differences


def _fields(model) -> dict:
    """Everything of a reaction and a metabolite that ``diff_models`` does not compare."""
    def subsystem(value):
        return tuple(value) if isinstance(value, list | tuple) else (value,) if value else ()

    return {
        **{("rxn", r.id): (r.name, subsystem(r.subsystem), dict(r.annotation), dict(r.notes))
           for r in model.reactions},
        **{("met", m.id): (m.name, m.formula or "", m.charge or 0, m.compartment,
                           dict(m.annotation))
           for m in model.metabolites},
    }


def test_yeast_gem_agrees_with_matlab():
    """The conversion of yeast-GEM, needs ``$LIPIDS_PARITY_DIR`` (see tests/parity/README.md).

    The directory holds ``config.yml`` with its tables and ``pooled.yml``, and ``slime.yml``,
    the SLIME model that MATLAB's ``slimer`` builds from it. The Python ``slimer`` must give
    the same model: what ``diff_models`` compares, and also the names, subsystems, notes and
    annotations of the reactions and the names, formulas, charges and annotations of the
    metabolites.
    """
    root = os.environ.get("LIPIDS_PARITY_DIR")
    if not root:
        pytest.skip("LIPIDS_PARITY_DIR is not set")
    folder = Path(root)
    config = read_config(folder / "config.yml")
    built = slimer(read_yaml_model(folder / "pooled.yml"), config, log=lambda *_: None)
    expected = read_yaml_model(folder / "slime.yml")
    report = diff_models(built, expected, max_per_category=10)
    assert not report.differences, report.differences[:10]
    ours, theirs = _fields(built), _fields(expected)
    assert ours.keys() == theirs.keys()
    different = [key for key in ours if ours[key] != theirs[key]]
    assert not different, [(key, ours[key], theirs[key]) for key in different[:3]]
