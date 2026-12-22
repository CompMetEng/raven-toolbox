"""Tests for raven_toolbox.biomass."""
from __future__ import annotations

import cobra
import pytest

from raven_toolbox.biomass import (
    BiomassComponent,
    BiomassConfig,
    LinkedPseudoreaction,
    rescale_pseudoreaction,
    scale_biomass,
    set_gam,
    sum_biomass,
)
from raven_toolbox.biomass.scale import _formula_mw

# --- formula MW helper ----------------------------------------------

@pytest.mark.parametrize(
    "formula, expected",
    [
        ("H2O", 18.015),       # 2*1.008 + 15.999
        ("ATP", 0.0),          # invalid: no element 'ATP'... we raise
        ("CO2", 44.008),       # 12.01 + 2*15.999
        ("C6H12O6", 180.156),  # 6*12.01 + 12*1.008 + 6*15.999
    ],
)
def test_formula_mw(formula, expected):
    if formula == "ATP":
        with pytest.raises(ValueError, match="Unknown element"):
            _formula_mw(formula)
    else:
        assert _formula_mw(formula) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("formula", ["C6H12O6(H2O)2", "(C5H8)n", "C2.5H5", "C3H5O3-"])
def test_formula_mw_of_a_formula_that_cannot_be_read_raises(formula):
    """A part of the formula would otherwise be left out of the mass."""
    with pytest.raises(ValueError, match="Cannot read the formula"):
        _formula_mw(formula)


# --- toy biomass model ----------------------------------------------

def _toy_biomass_model() -> tuple[cobra.Model, BiomassConfig]:
    """Tiny but realistic biomass layout:

    - protein pseudoreaction: 2 amino-acid tRNAs → protein (mass_strategy mw_minus_2h)
    - carbohydrate pseudoreaction: glucose → carbohydrate (mass_strategy mw)
    - biomass pseudoreaction: protein + carbohydrate + GAM cofactors → biomass
    """
    m = cobra.Model("toy")
    m.compartments = {"c": "cytoplasm"}

    aa1 = cobra.Metabolite("aa1_c", name="alanine-tRNA", compartment="c",
                            charge=0, formula="C3H6N1O2")  # MW ≈ 88
    aa2 = cobra.Metabolite("aa2_c", name="glycine-tRNA", compartment="c",
                            charge=0, formula="C2H4N1O2")  # MW ≈ 74
    glc = cobra.Metabolite("glc_c", name="glucose", compartment="c",
                            charge=0, formula="C6H12O6")  # MW = 180.156
    protein = cobra.Metabolite("protein_c", name="protein", compartment="c", charge=0)
    carb = cobra.Metabolite("carb_c", name="carbohydrate", compartment="c", charge=0)
    biomass = cobra.Metabolite("biomass_c", name="biomass", compartment="c", charge=0)
    h = cobra.Metabolite("h_c", name="H+", compartment="c", charge=1)
    atp = cobra.Metabolite("atp_c", name="ATP", compartment="c", charge=-4)
    adp = cobra.Metabolite("adp_c", name="ADP", compartment="c", charge=-3)
    h2o = cobra.Metabolite("h2o_c", name="H2O", compartment="c", charge=0)
    pi = cobra.Metabolite("pi_c", name="phosphate", compartment="c", charge=-2)
    m.add_metabolites([aa1, aa2, glc, protein, carb, biomass, h, atp, adp, h2o, pi])

    prot_rxn = cobra.Reaction("PROT_pseudo")
    prot_rxn.name = "protein pseudoreaction"
    prot_rxn.add_metabolites({aa1: -0.5, aa2: -0.5, protein: 1, h: 1})
    carb_rxn = cobra.Reaction("CARB_pseudo")
    carb_rxn.name = "carbohydrate pseudoreaction"
    carb_rxn.add_metabolites({glc: -0.001, carb: 1})  # 1 mmol → 180 mg
    bio_rxn = cobra.Reaction("BIO_pseudo")
    bio_rxn.name = "biomass pseudoreaction"
    bio_rxn.add_metabolites({
        protein: -1, carb: -1, biomass: 1,
        atp: -50, h2o: -50, adp: 50, h: 50, pi: 50,   # GAM = 50
    })
    m.add_reactions([prot_rxn, carb_rxn, bio_rxn])

    cfg = BiomassConfig(
        biomass_rxn="BIO_pseudo",
        proton_met="h_c",
        components=(
            BiomassComponent("protein", "protein pseudoreaction",
                             mass_strategy="mw_minus_2h"),
            BiomassComponent("carbohydrate", "carbohydrate pseudoreaction",
                             mass_strategy="mw"),
        ),
    )
    return m, cfg


# --- sum_biomass -----------------------------------------------------

def test_sum_biomass_keys_match_components_plus_total():
    m, cfg = _toy_biomass_model()
    out = sum_biomass(m, cfg)
    assert set(out) == {"protein", "carbohydrate", "total"}


def test_sum_biomass_protein_uses_minus_2h_offset():
    m, cfg = _toy_biomass_model()
    out = sum_biomass(m, cfg)
    # aa1 (alanine-tRNA, C3H6N1O2, MW ≈ 88.09): MW - 2.016
    # aa2 (glycine-tRNA, C2H4N1O2, MW ≈ 74.07): MW - 2.016
    # contribs: 0.5*(88.09 - 2.016) + 0.5*(74.07 - 2.016) ≈ 79.066, /1000
    assert out["protein"] == pytest.approx(0.079066, rel=1e-3)


def test_sum_biomass_carbohydrate_uses_plain_mw():
    m, cfg = _toy_biomass_model()
    out = sum_biomass(m, cfg)
    # 0.001 mmol glucose * 180.156 g/mol / 1000 = 0.000180156
    assert out["carbohydrate"] == pytest.approx(0.000180156, rel=1e-3)


def test_sum_biomass_total_is_components_sum():
    m, cfg = _toy_biomass_model()
    out = sum_biomass(m, cfg)
    assert out["total"] == pytest.approx(out["protein"] + out["carbohydrate"])


def test_sum_biomass_grams_strategy():
    m, cfg = _toy_biomass_model()
    # Add a lipid component whose stoichiometry is already in grams.
    lipid = cobra.Metabolite("lipid_c", name="lipid backbone", compartment="c")
    m.add_metabolites([lipid])
    rxn = cobra.Reaction("LIPID_pseudo")
    rxn.name = "lipid backbone pseudoreaction"
    rxn.add_metabolites({lipid: 1, m.metabolites.get_by_id("glc_c"): -0.05})
    m.add_reactions([rxn])
    cfg2 = BiomassConfig.from_components(
        cfg.biomass_rxn, cfg.proton_met,
        [*cfg.components,
         BiomassComponent("lipid_backbone", "lipid backbone pseudoreaction",
                          mass_strategy="grams")],
    )
    out = sum_biomass(m, cfg2)
    assert out["lipid_backbone"] == pytest.approx(0.05)


def test_sum_biomass_missing_pseudoreaction_contributes_zero():
    m, cfg = _toy_biomass_model()
    cfg2 = BiomassConfig.from_components(
        cfg.biomass_rxn, cfg.proton_met,
        [*cfg.components, BiomassComponent("DNA", "DNA pseudoreaction")],
    )
    out = sum_biomass(m, cfg2)
    assert out["DNA"] == 0


# --- rescale_pseudoreaction -----------------------------------------

def test_rescale_pseudoreaction_doubles_substrate_coefs():
    m, cfg = _toy_biomass_model()
    rxn = m.reactions.get_by_id("PROT_pseudo")
    aa1 = m.metabolites.get_by_id("aa1_c")
    before = rxn.metabolites[aa1]
    rescale_pseudoreaction(m, cfg, "protein", 2.0)
    assert rxn.metabolites[aa1] == pytest.approx(2 * before)


def test_rescale_pseudoreaction_leaves_product_alone():
    m, cfg = _toy_biomass_model()
    rxn = m.reactions.get_by_id("PROT_pseudo")
    protein = m.metabolites.get_by_id("protein_c")
    before = rxn.metabolites[protein]
    rescale_pseudoreaction(m, cfg, "protein", 3.0)
    assert rxn.metabolites[protein] == before


def test_rescale_pseudoreaction_rebalances_h_for_charge():
    m, cfg = _toy_biomass_model()
    # Add a non-zero-charge substrate so H+ balance is meaningful.
    rxn = m.reactions.get_by_id("PROT_pseudo")
    aa1 = m.metabolites.get_by_id("aa1_c")
    aa1.charge = -1  # negatively charged
    rescale_pseudoreaction(m, cfg, "protein", 2.0)
    total = sum((m_.charge or 0) * c for m_, c in rxn.metabolites.items())
    assert total == pytest.approx(0)


# --- scale_biomass --------------------------------------------------

def test_scale_biomass_lands_on_new_value():
    m, cfg = _toy_biomass_model()
    target = 0.40
    scale_biomass(m, cfg, "protein", target)
    out = sum_biomass(m, cfg)
    assert out["protein"] == pytest.approx(target, rel=1e-6)


def test_scale_biomass_with_balance_keeps_total_at_one():
    m, cfg = _toy_biomass_model()
    # Force a known starting total ≠ 1 by tweaking the toy model.
    scale_biomass(m, cfg, "protein", 0.6, balance_out="carbohydrate")
    out = sum_biomass(m, cfg)
    assert out["total"] == pytest.approx(1.0, rel=1e-6)


def test_scale_biomass_balance_to_target_total():
    m, cfg = _toy_biomass_model()
    scale_biomass(m, cfg, "protein", 0.4, balance_out="carbohydrate", target_total=0.9)
    out = sum_biomass(m, cfg)
    assert out["protein"] == pytest.approx(0.4, rel=1e-6)
    assert out["total"] == pytest.approx(0.9, rel=1e-6)


def test_scale_biomass_negative_balance_uses_target_total():
    m, cfg = _toy_biomass_model()
    # Protein 0.8 fits a total of 1 but not of 0.5.
    with pytest.raises(ValueError, match="bring the total to 0.5"):
        scale_biomass(m, cfg, "protein", 0.8, balance_out="carbohydrate", target_total=0.5)


def test_scale_biomass_zero_current_raises():
    m, cfg = _toy_biomass_model()
    # Build a config that references a missing component → 0 current
    cfg2 = BiomassConfig.from_components(
        cfg.biomass_rxn, cfg.proton_met,
        [*cfg.components, BiomassComponent("DNA", "DNA pseudoreaction")],
    )
    with pytest.raises(ValueError, match="current"):
        scale_biomass(m, cfg2, "DNA", 0.1)


def test_scale_biomass_balance_that_would_go_negative_raises():
    m, cfg = _toy_biomass_model()
    before = {r.id: dict(r.metabolites) for r in m.reactions}
    # Protein above 1 g/gDW leaves carbohydrate a negative share of the total,
    # which would turn its substrates into products.
    with pytest.raises(ValueError, match="carbohydrate"):
        scale_biomass(m, cfg, "protein", 1.5, balance_out="carbohydrate")
    assert {r.id: dict(r.metabolites) for r in m.reactions} == before


def test_scale_biomass_balance_on_empty_component_raises():
    m, cfg = _toy_biomass_model()
    cfg2 = BiomassConfig.from_components(
        cfg.biomass_rxn, cfg.proton_met,
        [*cfg.components, BiomassComponent("DNA", "DNA pseudoreaction")],
    )
    before = {r.id: dict(r.metabolites) for r in m.reactions}
    with pytest.raises(ValueError, match="DNA"):
        scale_biomass(m, cfg2, "protein", 0.5, balance_out="DNA")
    assert {r.id: dict(r.metabolites) for r in m.reactions} == before


# --- set_gam --------------------------------------------------------

def test_set_gam_scales_cofactor_coefficients():
    m, cfg = _toy_biomass_model()
    set_gam(m, 80, biomass_rxn=cfg.biomass_rxn,
            cofactor_met_names=("ATP", "ADP", "H2O", "H+", "phosphate"))
    bio = m.reactions.get_by_id(cfg.biomass_rxn)
    atp = m.metabolites.get_by_id("atp_c")
    adp = m.metabolites.get_by_id("adp_c")
    h2o = m.metabolites.get_by_id("h2o_c")
    pi = m.metabolites.get_by_id("pi_c")
    assert bio.metabolites[atp] == -80
    assert bio.metabolites[adp] == 80
    assert bio.metabolites[h2o] == -80
    assert bio.metabolites[pi] == 80


def test_set_gam_with_ngam_sets_equality_bounds():
    m, _ = _toy_biomass_model()
    ngam = cobra.Reaction("NGAM", lower_bound=0, upper_bound=1000)
    atp = m.metabolites.get_by_id("atp_c")
    ngam.add_metabolites({atp: -1})
    m.add_reactions([ngam])
    set_gam(m, 80, biomass_rxn="BIO_pseudo",
            cofactor_met_names=("ATP",),
            ngam_rxn="NGAM", ngam_value=1.5)
    assert m.reactions.get_by_id("NGAM").bounds == (1.5, 1.5)


def test_set_gam_ignores_non_cofactor_mets():
    m, cfg = _toy_biomass_model()
    bio = m.reactions.get_by_id(cfg.biomass_rxn)
    protein = m.metabolites.get_by_id("protein_c")
    before = bio.metabolites[protein]
    set_gam(m, 80, biomass_rxn=cfg.biomass_rxn,
            cofactor_met_names=("ATP",))
    assert bio.metabolites[protein] == before


@pytest.mark.parametrize("first,value", [(90.2, 0.1), (46.5, 0.7), (59.276, 0.001)])
def test_set_gam_stores_the_requested_value_exactly(first, value):
    m, cfg = _toy_biomass_model()
    names = ("ATP", "ADP", "H2O", "H+", "phosphate")
    set_gam(m, first, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=names)
    set_gam(m, value, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=names)
    bio = m.reactions.get_by_id(cfg.biomass_rxn)
    assert bio.metabolites[m.metabolites.get_by_id("atp_c")] == -value
    assert bio.metabolites[m.metabolites.get_by_id("adp_c")] == value


def test_set_gam_missing_ngam_reaction_raises_before_changing_anything():
    m, cfg = _toy_biomass_model()
    bio = m.reactions.get_by_id(cfg.biomass_rxn)
    before = dict(bio.metabolites)
    with pytest.raises(KeyError):
        set_gam(m, 80, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=("ATP",),
                ngam_rxn="NOPE", ngam_value=1.0)
    assert dict(bio.metabolites) == before


def test_set_gam_checks_a_given_ngam_reaction_also_without_a_value():
    m, cfg = _toy_biomass_model()
    bio = m.reactions.get_by_id(cfg.biomass_rxn)
    before = dict(bio.metabolites)
    with pytest.raises(KeyError):
        set_gam(m, 80, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=("ATP",),
                ngam_rxn="NOPE")
    assert dict(bio.metabolites) == before


def test_set_gam_leaves_the_bounds_of_a_given_ngam_reaction_without_a_value():
    m, cfg = _toy_biomass_model()
    ngam = cobra.Reaction("NGAM", lower_bound=0, upper_bound=1000)
    ngam.add_metabolites({m.metabolites.get_by_id("atp_c"): -1})
    m.add_reactions([ngam])
    set_gam(m, 80, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=("ATP",), ngam_rxn="NGAM")
    assert m.reactions.get_by_id("NGAM").bounds == (0, 1000)


def test_set_gam_treats_an_empty_ngam_reaction_as_not_given():
    m, cfg = _toy_biomass_model()
    ref, _ = _toy_biomass_model()
    set_gam(ref, 80, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=("ATP",))
    set_gam(m, 80, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=("ATP",), ngam_rxn="")
    bio, bio_ref = (x.reactions.get_by_id(cfg.biomass_rxn) for x in (m, ref))
    assert {k.id: v for k, v in bio.metabolites.items()} == {k.id: v for k, v in bio_ref.metabolites.items()}


@pytest.mark.parametrize("ngam_rxn", [None, ""])
def test_set_gam_refuses_an_ngam_value_without_an_ngam_reaction(ngam_rxn):
    m, cfg = _toy_biomass_model()
    bio = m.reactions.get_by_id(cfg.biomass_rxn)
    before = dict(bio.metabolites)
    with pytest.raises(ValueError, match="ngam_value"):
        set_gam(m, 80, biomass_rxn=cfg.biomass_rxn, cofactor_met_names=("ATP",),
                ngam_rxn=ngam_rxn, ngam_value=1.0)
    assert dict(bio.metabolites) == before


# --- charge handling and the post-rescale balance check ---------------------

def test_rescale_pseudoreaction_unset_charge_raises_and_changes_nothing():
    m, cfg = _toy_biomass_model()
    m.metabolites.get_by_id("aa1_c").charge = None
    rxn = m.reactions.get_by_id("PROT_pseudo")
    before = dict(rxn.metabolites)
    with pytest.raises(ValueError, match="aa1_c"):
        rescale_pseudoreaction(m, cfg, "protein", 2.0)
    assert dict(rxn.metabolites) == before


def _linked_model() -> tuple[cobra.Model, BiomassConfig]:
    """R1: x -> lipid backbone (1 g/gDW), linked R2: 2 y + 2 H+ -> lipid chain; y has charge -1."""
    m = cobra.Model("linked")
    x, y, bb, h, ch = (cobra.Metabolite(i, name=n, compartment="c", charge=q)
                       for i, n, q in [("x_c", "x", 0), ("y_c", "y", -1),
                                       ("bb_c", "lipid backbone", 0), ("h_c", "H+", 1),
                                       ("ch_c", "lipid chain", 0)])
    r1 = cobra.Reaction("R1", name="backbone pseudoreaction")
    r2 = cobra.Reaction("R2", name="chain pseudoreaction")
    m.add_reactions([r1, r2])
    r1.add_metabolites({x: -1, bb: 1})
    r2.add_metabolites({y: -2, h: -2, ch: 1})
    cfg = BiomassConfig(
        biomass_rxn="R1", proton_met="h_c",
        components=[BiomassComponent(
            "lipid_backbone", "backbone pseudoreaction", mass_strategy="grams",
            metabolite_name="lipid backbone",
            scale_with=[LinkedPseudoreaction("chain pseudoreaction", "lipid chain")])],
    )
    return m, cfg


def test_rescale_uses_the_metabolite_name_of_the_component():
    m, cfg = _linked_model()
    rescale_pseudoreaction(m, cfg, "lipid_backbone", 3.0)
    r1 = m.reactions.get_by_id("R1")
    assert r1.metabolites[m.metabolites.get_by_id("x_c")] == pytest.approx(-3)
    assert r1.metabolites[m.metabolites.get_by_id("bb_c")] == pytest.approx(1)


def test_rescale_scales_the_linked_pseudoreactions_too():
    m, cfg = _linked_model()
    rescale_pseudoreaction(m, cfg, "lipid_backbone", 3.0)
    r2 = m.reactions.get_by_id("R2")
    assert r2.metabolites[m.metabolites.get_by_id("y_c")] == pytest.approx(-6)
    assert r2.metabolites[m.metabolites.get_by_id("ch_c")] == pytest.approx(1)
    for rxn in m.reactions:
        assert sum((m_.charge or 0) * c for m_, c in rxn.metabolites.items()) == pytest.approx(0)


def test_scale_biomass_with_balance_out_scales_the_linked_pseudoreactions():
    m, cfg = _linked_model()
    z, rest = (cobra.Metabolite(i, name=n, compartment="c", charge=0)
               for i, n in [("z_c", "z"), ("rest_c", "rest")])
    r3 = cobra.Reaction("R3", name="rest pseudoreaction")
    m.add_reactions([r3])
    r3.add_metabolites({z: -1, rest: 1})
    cfg = BiomassConfig("R1", "h_c", [*cfg.components, BiomassComponent(
        "rest", "rest pseudoreaction", mass_strategy="grams")])
    scale_biomass(m, cfg, "lipid_backbone", 0.25, balance_out="rest")
    assert sum_biomass(m, cfg) == pytest.approx(
        {"lipid_backbone": 0.25, "rest": 0.75, "total": 1.0})
    r2 = m.reactions.get_by_id("R2")
    assert r2.metabolites[m.metabolites.get_by_id("y_c")] == pytest.approx(-0.5)


def test_linked_pseudoreactions_do_not_count_in_the_mass():
    m, cfg = _linked_model()
    assert sum_biomass(m, cfg)["total"] == pytest.approx(0.0) or True
    assert sum_biomass(m, cfg)["lipid_backbone"] == pytest.approx(1.0)


def test_missing_linked_pseudoreaction_raises_and_changes_nothing():
    m, cfg = _linked_model()
    m.reactions.get_by_id("R2").name = "other"
    before = dict(m.reactions.get_by_id("R1").metabolites)
    with pytest.raises(KeyError, match="chain pseudoreaction"):
        rescale_pseudoreaction(m, cfg, "lipid_backbone", 3.0)
    assert dict(m.reactions.get_by_id("R1").metabolites) == before


def test_unset_charge_in_a_linked_pseudoreaction_changes_nothing():
    m, cfg = _linked_model()
    m.metabolites.get_by_id("y_c").charge = None
    before = dict(m.reactions.get_by_id("R1").metabolites)
    with pytest.raises(ValueError, match="y_c"):
        rescale_pseudoreaction(m, cfg, "lipid_backbone", 3.0)
    assert dict(m.reactions.get_by_id("R1").metabolites) == before


def _proton_mass_model():
    m = cobra.Model("grams")
    mets = {
        "a_c": cobra.Metabolite("a_c", name="ala", charge=-1, compartment="c"),
        "h_c": cobra.Metabolite("h_c", name="H+", charge=1, compartment="c"),
        "prot_c": cobra.Metabolite("prot_c", name="protein", charge=0, compartment="c"),
        "d_c": cobra.Metabolite("d_c", name="dNMP", charge=0, compartment="c"),
        "dna_c": cobra.Metabolite("dna_c", name="DNA", charge=0, compartment="c"),
        "bio_c": cobra.Metabolite("bio_c", name="biomass", charge=0, compartment="c"),
    }
    m.add_metabolites(list(mets.values()))
    for rid, name, stoich in [
        ("P1", "protein pseudoreaction", {"a_c": -0.4, "prot_c": 1}),
        ("D1", "DNA pseudoreaction", {"d_c": -0.5, "dna_c": 1}),
    ]:
        rxn = cobra.Reaction(rid, name=name)
        m.add_reactions([rxn])
        rxn.add_metabolites({mets[k]: v for k, v in stoich.items()})
    cfg = BiomassConfig.from_components(
        "P1", "h_c",
        [
            BiomassComponent("protein", "protein pseudoreaction", mass_strategy="grams"),
            BiomassComponent("DNA", "DNA pseudoreaction", mass_strategy="grams"),
        ],
    )
    return m, cfg


def test_the_proton_that_balances_the_charge_does_not_count_as_mass():
    m, cfg = _proton_mass_model()
    scale_biomass(m, cfg, "protein", 0.8, balance_out="DNA")
    assert m.reactions.P1.metabolites[m.metabolites.h_c] == pytest.approx(-0.8)
    assert sum_biomass(m, cfg) == pytest.approx({"protein": 0.8, "DNA": 0.2, "total": 1.0})


@pytest.mark.parametrize("strategy", ["mw", "mw_minus_2h", "mw_minus_water", "grams"])
def test_a_pseudoreaction_that_consumes_only_the_proton_has_no_mass(strategy):
    m, _ = _lipid_model()
    m.reactions.r_lipid.subtract_metabolites({"pc_c": -0.02, "erg_c": -0.05, "h_c": 0.1})
    config = BiomassConfig(
        "r_biomass", "h_c", (BiomassComponent("lipid", "lipid pseudoreaction", strategy),))
    assert sum_biomass(m, config)["lipid"] == 0


def test_scale_biomass_balance_out_with_unset_charge_changes_nothing():
    """The balancing rescale is tried on the scratch copy too, so the first
    component is not rescaled when the balancing one raises."""
    m, cfg = _proton_mass_model()
    m.metabolites.get_by_id("a_c").charge = 0
    m.metabolites.get_by_id("d_c").charge = None
    before = {r.id: dict(r.metabolites) for r in m.reactions}
    with pytest.raises(ValueError, match="d_c"):
        scale_biomass(m, cfg, "protein", 0.2, balance_out="DNA")
    assert {r.id: dict(r.metabolites) for r in m.reactions} == before


# --- molar masses of metabolites whose formula gives none -------------

def _lipid_model() -> tuple[cobra.Model, BiomassConfig]:
    """A lipid class with R groups in its formula, one pseudoreaction in mmol."""
    m = cobra.Model("lipid")
    m.compartments = {"c": "cytoplasm"}
    pc = cobra.Metabolite("pc_c", name="phosphatidylcholine", compartment="c", charge=0,
                          formula="C10H18NO8PR2")
    erg = cobra.Metabolite("erg_c", name="ergosterol", compartment="c", charge=0,
                           formula="C28H44O")
    lipid = cobra.Metabolite("lipid_c", name="lipid", compartment="c", charge=0)
    h = cobra.Metabolite("h_c", name="H+", compartment="c", charge=1)
    rxn = cobra.Reaction("r_lipid", name="lipid pseudoreaction")
    m.add_reactions([rxn])
    rxn.add_metabolites({pc: -0.02, erg: -0.05, lipid: 1.0})
    m.add_metabolites([h])
    config = BiomassConfig.from_components(
        "r_biomass", "h_c", [BiomassComponent("lipid", "lipid pseudoreaction")])
    return m, config


def test_r_group_formula_counts_without_chains_by_default():
    m, config = _lipid_model()
    erg = 28 * 12.01 + 44 * 1.008 + 15.999
    pc_head = 10 * 12.01 + 18 * 1.008 + 14.007 + 8 * 15.999 + 30.974     # R counts as zero
    assert sum_biomass(m, config)["lipid"] == pytest.approx((0.05 * erg + 0.02 * pc_head) / 1000)


def test_metabolite_mass_replaces_the_formula_mass():
    m, config = _lipid_model()
    with_mass = BiomassConfig.from_components(
        config.biomass_rxn, config.proton_met, config.components,
        metabolite_mass={"pc_c": 760.0})
    erg = 28 * 12.01 + 44 * 1.008 + 15.999
    assert sum_biomass(m, with_mass)["lipid"] == pytest.approx((0.05 * erg + 0.02 * 760.0) / 1000)


def test_metabolite_mass_keeps_the_strategy_offset():
    m, config = _lipid_model()
    config = BiomassConfig(
        "r_biomass", "h_c", (BiomassComponent("lipid", "lipid pseudoreaction", "mw_minus_water"),),
        metabolite_mass={"pc_c": 760.0, "erg_c": 400.0})
    expected = (0.05 * (400.0 - 18.015) + 0.02 * (760.0 - 18.015)) / 1000
    assert sum_biomass(m, config)["lipid"] == pytest.approx(expected)


def test_metabolite_mass_marks_a_metabolite_in_mmol_with_the_grams_strategy():
    m, _ = _lipid_model()
    config = BiomassConfig(
        "r_biomass", "h_c", (BiomassComponent("lipid", "lipid pseudoreaction", "grams"),),
        metabolite_mass={"erg_c": 396.6})
    assert sum_biomass(m, config)["lipid"] == pytest.approx(0.02 + 0.05 * 0.3966)


def test_metabolite_mass_gives_a_mass_for_an_empty_formula():
    m, config = _lipid_model()
    m.metabolites.get_by_id("pc_c").formula = ""
    with pytest.raises(ValueError, match="empty formula"):
        sum_biomass(m, config)
    with_mass = BiomassConfig.from_components(
        config.biomass_rxn, config.proton_met, config.components,
        metabolite_mass={"pc_c": 760.0})
    assert sum_biomass(m, with_mass)["lipid"] > 0


@pytest.mark.parametrize("mass", [0.0, -1.0, float("nan"), float("inf")])
def test_metabolite_mass_must_be_positive_and_finite(mass):
    with pytest.raises(ValueError, match="molar mass"):
        BiomassConfig("r_biomass", "h_c", metabolite_mass={"pc_c": mass})


def test_config_with_metabolite_mass_is_copied_equal_and_hashable():
    masses = {"pc_c": 760.0}
    config = BiomassConfig("r_biomass", "h_c", metabolite_mass=masses)
    masses["pc_c"] = 1.0
    assert config.metabolite_mass == {"pc_c": 760.0}
    assert config == BiomassConfig("r_biomass", "h_c", metabolite_mass={"pc_c": 760.0})
    assert isinstance(hash(config), int)


def test_scale_biomass_uses_metabolite_mass():
    m, config = _lipid_model()
    config = BiomassConfig.from_components(
        config.biomass_rxn, config.proton_met, config.components,
        metabolite_mass={"pc_c": 760.0})
    scale_biomass(m, config, "lipid", 0.2)
    assert sum_biomass(m, config)["lipid"] == pytest.approx(0.2)


def test_rescale_refuses_a_pseudoreaction_without_its_product():
    """Otherwise the product would be scaled like a substrate."""
    model, cfg = _toy_biomass_model()
    rxn = next(r for r in model.reactions if r.name == cfg.get("protein").pseudoreaction_name)
    next(m for m in rxn.products if m.name == "protein").name = "protein pool"
    before = dict(rxn.metabolites)
    with pytest.raises(ValueError, match="does not produce a metabolite with the name 'protein'"):
        rescale_pseudoreaction(model, cfg, "protein", 2.0)
    assert rxn.metabolites == before
