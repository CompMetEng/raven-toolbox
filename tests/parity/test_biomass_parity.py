"""Tier 1: the biomass mass fractions with given molar masses agree with MATLAB RAVEN.

``getBiomassFractions`` and ``sum_biomass`` compute the mass fraction of a pseudoreaction from the
formulas of its substrates, or from ``metabolite_mass`` where a formula does not give a mass (a
lipid class with R groups). The oracle ``biomass_metabolite_mass.json`` holds what MATLAB returned
on ``tests/data/parity/biomass_lipid.yml`` for four settings, recorded by
``scripts/parity/generate_oracles.m('biomass')``.
"""
from __future__ import annotations

import pytest

from raven_toolbox.biomass import BiomassComponent, BiomassConfig, sum_biomass
from raven_toolbox.io import read_yaml_model

pytestmark = pytest.mark.parity

CASES = ["formula", "given", "given_minus_water", "grams"]


def _as_list(value) -> list:
    """MATLAB's JSON writes a single number or id without brackets."""
    return value if isinstance(value, list) else [value]


@pytest.mark.parametrize("case", CASES)
def test_metabolite_mass_fraction_matches_matlab_oracle(parity_fixture_dir, oracle, case):
    expected = oracle("biomass_metabolite_mass")[case]
    model = read_yaml_model(parity_fixture_dir / "biomass_lipid.yml")
    ids = _as_list(expected["ids"])
    masses = [float(x) for x in _as_list(expected["masses"])]
    config = BiomassConfig(
        "r_biomass", "h_c",
        (BiomassComponent("lipid", "lipid pseudoreaction", expected["strategy"]),),
        metabolite_mass=dict(zip(ids, masses, strict=True)))
    assert sum_biomass(model, config)["lipid"] == pytest.approx(expected["lipid"], rel=1e-9)
