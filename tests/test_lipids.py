"""Tests for the lipids package (conversion between pooled and SLIME lipid models).

The tests on a model need a yeast-GEM SLIME model and the lipid config of yeast-GEM
(a ``config.yml`` with the ``lipid_conversion:`` section, the tables are not read). Set
``LIPIDS_TEST_MODEL`` to the model YAML file and ``LIPIDS_TEST_CONFIG`` to the ``config.yml``.
Without them these tests are skipped.
"""
import os
import re
from pathlib import Path

import numpy as np
import pytest

from raven_toolbox.lipids import formula as F
from raven_toolbox.lipids.config import LipidConfig, read_config, write_config
from raven_toolbox.lipids.profile import read_profile, write_profile
from raven_toolbox.lipids.species import (
    LipidClass,
    build_species_name,
    parse_species_name,
    strip_chain_annotation,
)


# ---------------------------------------------------------------------------
# formula
# ---------------------------------------------------------------------------
def test_generic_and_specific_formula_are_inverse():
    pc = "C40H78NO8P"                                   # PC (1-16:0, 2-16:1)
    generic = F.to_generic(pc, ["16:0", "16:1"])
    assert generic == "C10H18NO8PR2"
    assert F.to_specific(generic, ["16:0", "16:1"]) == pc


def test_mass_uses_the_biomass_atomic_masses():
    # PC 16:0/16:1 and palmitate with C 12.01, H 1.008, N 14.007, O 15.999, P 30.974
    assert F.mass(F.parse("C40H78NO8P")) == pytest.approx(731.997, abs=1e-3)
    assert F.mass(F.parse("C16H32O2")) == pytest.approx(256.414, abs=1e-3)
    assert F.mass(F.parse("C10H18NO8PR2")) == pytest.approx(F.mass(F.parse("C10H18NO8P")))


def test_parse_rejects_malformed_formula():
    with pytest.raises(ValueError):
        F.parse("C16h32")


# ---------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------
def test_parse_positional_with_gap():
    assert parse_species_name("monolysocardiolipin (1-16:0, 2-18:1, 4-16:1)") == (
        "monolysocardiolipin", "positional", ("16:0", "18:1", "", "16:1"))


def test_parse_single_and_plain_names():
    assert parse_species_name("1-monoglyceride (16:0)") == ("1-monoglyceride", "single", ("16:0",))
    assert parse_species_name("ergosterol") is None
    assert parse_species_name("inositol-P-ceramide B' (C24)") is None


def test_build_name_round_trips():
    pc = LipidClass(name="phosphatidylcholine", positions=2, name_style="positional", formula="")
    name = "phosphatidylcholine (1-16:0, 2-18:1)"
    cls, _, chains = parse_species_name(name)
    assert build_species_name(pc, chains) == name


def test_strip_chain_annotation_removes_the_generated_suffix():
    assert strip_chain_annotation("MLCL:PC acyltransferase (16:0;16:1;18:0;16:1), mitochondrial") == \
        "MLCL:PC acyltransferase, mitochondrial"
    assert strip_chain_annotation("transfer (16:0;18:1|18:1;16:0)") == "transfer"


def test_strip_chain_annotation():
    assert strip_chain_annotation("TAG lipase (1-16:0, 2-16:1, 3-16:0), lipid particle") == \
        "TAG lipase, lipid particle"
    assert strip_chain_annotation("glycerol-3-phosphate acyltransferase (16:0), ER membrane") == \
        "glycerol-3-phosphate acyltransferase, ER membrane"


# ---------------------------------------------------------------------------
# conversion of yeast-GEM
# ---------------------------------------------------------------------------
MODEL = os.environ.get("LIPIDS_TEST_MODEL", "")
CONFIG_YML = Path(os.environ.get("LIPIDS_TEST_CONFIG", ""))
needs_model = pytest.mark.skipif(
    not (Path(MODEL).is_file() and CONFIG_YML.is_file()),
    reason="LIPIDS_TEST_MODEL and LIPIDS_TEST_CONFIG not set",
)


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    from raven_toolbox.io import read_yaml_model
    from raven_toolbox.lipids.collapse import unslimer

    slime = read_yaml_model(MODEL)
    growth = slime.slim_optimize()
    pooled = read_yaml_model(MODEL)
    config = unslimer(pooled, read_profile(CONFIG_YML), log=lambda *_: None)
    out = tmp_path_factory.mktemp("config") / "config.yml"
    write_config(config, out)
    return slime, growth, pooled, config, out


@needs_model
def test_pooled_model_has_no_chain_specific_lipids(converted):
    _, _, pooled, config, _ = converted
    for met in pooled.metabolites:
        parsed = parse_species_name(met.name)
        assert parsed is None or parsed[0] in config.excluded_classes, met.id
        assert not met.name.endswith(" backbone"), met.id
        assert not re.match(r"^C\d+:\d+ chain$", met.name), met.id


@needs_model
def test_pooled_model_ids_are_numeric(converted):
    _, _, pooled, _, _ = converted
    for obj in list(pooled.metabolites) + list(pooled.reactions):
        assert re.match(r"^[sr]_\d{4}$", obj.id), obj.id


@needs_model
def test_pooled_growth_matches_slime_model(converted):
    _, growth, pooled, _, _ = converted
    assert pooled.slim_optimize() == pytest.approx(growth, rel=1e-3)


@needs_model
def test_config_ids_against_pooled_model(converted):
    """Created ids are absent from the pooled model; referenced ids are present."""
    from raven_toolbox.lipids.validate import validate_config

    _, _, pooled, config, _ = converted
    assert validate_config(pooled, config) == []


def test_validate_config_reports_bad_ids():
    from raven_toolbox.lipids.validate import validate_config

    model, config = _toy()
    config.species[0].parent_met = "s_9999"
    config.reactions[0].parent_rxn = "r_9999"
    config.species[0].split_rxn_id = "r_0001"
    problems = validate_config(model, config)
    assert any("s_9999" in p for p in problems)
    assert any("r_9999" in p for p in problems)
    assert any("split reaction r_0001 is in the model" in p for p in problems)
    model, config = _toy()
    assert validate_config(model, config) == []


@needs_model
def test_config_round_trip(converted):
    _, _, _, config, out = converted
    again = read_config(out)
    assert again.chains == config.chains
    assert again.classes == config.classes
    assert again.species == config.species
    assert again.reactions == config.reactions
    assert again.exceptions == config.exceptions
    assert again.unexpanded == config.unexpanded
    assert again.pools == config.pools
    assert again.class_abundance == config.class_abundance
    assert again.chain_abundance == config.chain_abundance


@needs_model
def test_config_and_profile_are_read_and_written_with_string_paths(converted, tmp_path):
    from raven_toolbox.lipids import write_config

    _, _, _, config, _ = converted
    target = str(tmp_path / "config.yml")
    write_config(config, target)
    assert read_config(target).classes == config.classes
    assert read_profile(CONFIG_YML) == read_profile(str(CONFIG_YML))


# ---------------------------------------------------------------------------
# slimer on a small model
# ---------------------------------------------------------------------------
def _toy(ambiguous: bool = False):
    """A pooled model with two lyso classes, a diacyl class and one acylation reaction."""
    import cobra

    from raven_toolbox.lipids.config import LipidConfig, ReactionRow
    from raven_toolbox.lipids.species import Chain, Species

    model = cobra.Model("toy")
    model.compartments = {"c": "cytoplasm"}

    def met(met_id, name, formula="", charge=0):
        return cobra.Metabolite(met_id, name=name, formula=formula, charge=charge, compartment="c")

    mets = {row[0]: met(*row) for row in [
        ("s_0001", "lyso A", "C3R"), ("s_0002", "lyso B", "C3R"), ("s_0003", "diacyl", "C4R2"),
        ("s_0004", "acyl-CoA", "C2R"), ("s_0005", "coenzyme A"), ("s_0006", "acyl-CoA 16:0", "C2R"),
        ("s_0007", "acyl-CoA 18:1", "C2R"), ("s_0008", "lipid"), ("s_0009", "H+", "H", 1)]}
    model.add_metabolites(list(mets.values()))
    pool = cobra.Reaction("r_0001", name="acyl-CoA pool", lower_bound=-1000, upper_bound=1000)
    acylation = cobra.Reaction("r_0002", name="acylation", lower_bound=0, upper_bound=1000)
    bio = cobra.Reaction("r_0003", name="lipid pseudoreaction", lower_bound=0, upper_bound=1000)
    model.add_reactions([pool, acylation, bio])
    pool.add_metabolites({mets["s_0006"]: -0.5, mets["s_0007"]: -0.5, mets["s_0004"]: 1})
    if ambiguous:
        acylation.add_metabolites({mets["s_0001"]: -1, mets["s_0002"]: -1, mets["s_0003"]: 1})
    else:
        acylation.add_metabolites({mets["s_0001"]: -1, mets["s_0004"]: -1, mets["s_0003"]: 1,
                                   mets["s_0005"]: 1})
    bio.add_metabolites({mets["s_0008"]: 1, mets["s_0003"]: -0.001})

    chains = [Chain("16:0", "C16H32O2", chain_met="s_9001", acyl_coa=["s_0006"]),
              Chain("18:1", "C18H34O2", chain_met="s_9002", acyl_coa=["s_0007"])]
    classes = [LipidClass("lyso A", 1, "single", "C3R", biomass_met=""),
               LipidClass("lyso B", 1, "single", "C3R"),
               LipidClass("diacyl", 2, "positional", "C4R2")]
    species = []
    for label in ("16:0", "18:1"):
        species.append(Species("lyso A", "c", (label,), "s_0001"))
        species.append(Species("lyso B", "c", (label,), "s_0002"))
    for chain_pair in (("16:0", "18:1"), ("18:1", "16:0"), ("16:0", "16:0"), ("18:1", "18:1")):
        species.append(Species("diacyl", "c", chain_pair, "s_0003"))
    config = LipidConfig(
        pooled_biomass_rxn="r_0003", chains=chains, classes=classes, species=species,
        slime_layer={"backbone_rxn": "r_9001", "chain_rxn": "r_9002", "merge_rxn": "r_0003",
                     "backbone_exchange": "r_9003", "chain_exchange": "r_9004",
                     "backbone_met": "s_9003", "chain_met": "s_9004", "lipid_met": "s_0008"},
        pools={"acyl_coa": {"c": {"met": "s_0004", "rxn": "r_0001"}}},
        class_abundance={}, chain_abundance={"16:0": {"REF": 0.5}, "18:1": {"REF": 0.5}})
    config.reactions = [ReactionRow("r_0002", "16:0;18:1", "r_0002", "acylation (16:0;18:1)")]
    return model, config


def test_slimer_expands_by_chain_balance():
    from raven_toolbox.lipids.expand import slimer

    model, config = _toy()
    slimer(model, config, log=lambda *_: None)
    assert "r_0001" not in model.reactions and "s_0004" not in model.metabolites
    assert "s_0001" not in model.metabolites
    # one expansion per configuration of the diacyl species, the lyso chain at position 1
    expanded = [r for r in model.reactions if r.id.startswith("slr_") or r.id == "r_0002"]
    assert len(expanded) == 4
    kept = model.reactions.get_by_id("r_0002")
    assert kept.name == "acylation (16:0;18:1)"
    assert {m.id for m in kept.metabolites} == {"slm_0001_160", "s_0007", "slm_0003_160_181", "s_0005"}
    assert model.metabolites.get_by_id("slm_0003_160_181").formula == \
        F.to_specific("C4R2", ["16:0", "18:1"])
    assert model.metabolites.get_by_id("slm_0001_181").name == "lyso A (18:1)"


def test_expanded_reactions_do_not_share_notes_with_each_other():
    """A note written for one expansion stays with that expansion."""
    from raven_toolbox.lipids.expand import slimer

    model, config = _toy()
    model.reactions.get_by_id("r_0002").notes = {"note": "parent note"}
    config.reactions[0].note = "note of the table row"
    slimer(model, config, log=lambda *_: None)
    notes = {r.id: r.notes.get("note") for r in model.reactions
             if r.id.startswith("slr_") or r.id == "r_0002"}
    assert notes["r_0002"] == "note of the table row"
    assert sorted(v for k, v in notes.items() if k != "r_0002") == ["parent note"] * 3


def test_slimer_refuses_existing_created_ids():
    from raven_toolbox.lipids.expand import SlimerError, slimer

    model, config = _toy()
    import cobra
    model.add_metabolites([cobra.Metabolite("slm_0003_160_181", compartment="c")])
    with pytest.raises(SlimerError, match="already contains"):
        slimer(model, config, log=lambda *_: None)


def test_slimer_ambiguity_is_strict_by_default():
    from raven_toolbox.lipids.expand import SlimerError, slimer

    model, config = _toy(ambiguous=True)
    with pytest.raises(SlimerError, match="r_0002"):
        slimer(model, config, log=lambda *_: None)
    model, config = _toy(ambiguous=True)
    slimer(model, config, ambiguity="first", log=lambda *_: None)
    assert len([r for r in model.reactions if r.id.startswith("slr_") or r.id == "r_0002"]) == 4


# ---------------------------------------------------------------------------
# slimer(unslimer(published)) against published
# ---------------------------------------------------------------------------
# yeast-GEM writes the SLIME coefficients with older atomic masses (H 1.00794 and so on), so
# the coefficients agree within this absolute tolerance, except for four split reactions of
# phosphatidylcholine. Their backbone coefficient is 0.016 (16 g/mol) below the mass of the
# species formula in the published model; the rebuilt model has the mass of the formula.
PUBLISHED_COEFFICIENT_TOL = 1e-3
PUBLISHED_PC_COEFFICIENTS = {"r_3990", "r_3991", "r_3994", "r_3995"}


def _listed(report, prefix):
    import ast
    for line in report.differences:
        if line.startswith(prefix):
            return ast.literal_eval(line[line.index("["):line.rindex("]") + 1])
    return []


@needs_model
def test_slimer_reproduces_published_model(converted):
    from raven_toolbox.comparison import diff_models
    from raven_toolbox.lipids.expand import slimer

    published, growth, pooled, config, out = converted
    rebuilt = slimer(pooled.copy(), read_config(out), log=lambda *_: None)
    report = diff_models(
        rebuilt, published, stoichiometry_tol=PUBLISHED_COEFFICIENT_TOL, max_per_category=100000
    )

    # Reactions and metabolites of the SLIME layer of excluded classes, of classes that are
    # not in biomass, and the transports of their backbones exist only in the published model.
    assert not _listed(report, "reactions only in A")
    assert not _listed(report, "metabolites only in A")
    for rxn_id in _listed(report, "reactions only in B"):
        rxn = published.reactions.get_by_id(rxn_id)
        assert "SLIME rxn" in rxn.name or all(m.name.endswith(" backbone") for m in rxn.metabolites), rxn_id
    for met_id in _listed(report, "metabolites only in B"):
        name = published.metabolites.get_by_id(met_id).name
        assert name.endswith(" backbone") or re.match(r"^C\d+:\d+ chain$", name), met_id

    other = [d for d in report.differences if "only in" not in d]
    unexpected = [d for d in other if d.split(":")[0] not in PUBLISHED_PC_COEFFICIENTS]
    assert not unexpected, unexpected[:10]


@needs_model
def test_slimer_is_idempotent_on_its_own_output(converted):
    """Collapse a rebuilt SLIME model and rebuild it: the second model equals the first."""
    from raven_toolbox.comparison import diff_models
    from raven_toolbox.lipids.collapse import unslimer
    from raven_toolbox.lipids.expand import slimer

    _, _, pooled, _, out = converted
    first = slimer(pooled.copy(), read_config(out), log=lambda *_: None)
    pooled_again = first.copy()
    config_again = unslimer(pooled_again, read_profile(CONFIG_YML), log=lambda *_: None)
    second = slimer(pooled_again, config_again, log=lambda *_: None)
    report = diff_models(second, first, stoichiometry_tol=1e-9, max_per_category=100000)
    assert not report.differences, report.differences[:10]


@needs_model
def test_slimer_growth_matches_published_model(converted):
    from raven_toolbox.lipids.expand import slimer

    published, growth, pooled, config, out = converted
    rebuilt = slimer(pooled.copy(), read_config(out), log=lambda *_: None)
    assert rebuilt.slim_optimize() == pytest.approx(growth, rel=1e-3)


# ---------------------------------------------------------------------------
# lipid composition of the pooled model
# ---------------------------------------------------------------------------
@needs_model
def test_composition_of_default_condition_leaves_pooled_model_unchanged(converted):
    from raven_toolbox.comparison import diff_models
    from raven_toolbox.lipids.composition import set_lipid_composition

    _, _, pooled, config, _ = converted
    changed = set_lipid_composition(pooled.copy(), config)
    assert diff_models(changed, pooled, stoichiometry_tol=1e-12)


@needs_model
def test_composition_of_a_new_condition(converted):
    from raven_toolbox.lipids.composition import set_lipid_composition
    from raven_toolbox.lipids.expand import slimer

    _, _, pooled, config, _ = converted
    config = read_config(converted[4])
    for table in (config.class_abundance, config.chain_abundance):
        for values in table.values():
            values["NEW"] = values["REF"] * 1.1
    # A different chain profile with the same total chain mass, which the SLIME formulation
    # needs to stay feasible: a tenth of the 16:0 mass becomes 16:1.
    shift = 0.1 * config.chain_abundance["16:0"]["NEW"]
    config.chain_abundance["16:0"]["NEW"] -= shift
    config.chain_abundance["16:1"]["NEW"] += shift
    model = set_lipid_composition(pooled.copy(), config, "NEW")
    assert model.slim_optimize() > 0
    pc = config.classes[[c.name for c in config.classes].index("phosphatidylcholine")]
    old = {m.id: c for m, c in pooled.reactions.get_by_id(config.pooled_biomass_rxn).metabolites.items()}
    new = {m.id: c for m, c in model.reactions.get_by_id(config.pooled_biomass_rxn).metabolites.items()}
    assert new[pc.biomass_met] != pytest.approx(old[pc.biomass_met], rel=1e-6)
    # the SLIME model of the new condition is built from the same abundances
    rebuilt = slimer(model, config, "NEW", log=lambda *_: None)
    assert rebuilt.slim_optimize() > 0


def test_composition_rejects_missing_condition():
    from raven_toolbox.lipids.composition import CompositionError, set_lipid_composition

    model, config = _toy()
    config.pools = {"acyl_coa": {"c": {"met": "s_0004", "rxn": "r_0001"}}}
    with pytest.raises(CompositionError, match="NOPE"):
        set_lipid_composition(model, config, "NOPE")


def test_profile_round_trip_keeps_other_sections(tmp_path):
    from raven_toolbox.lipids.profile import UnslimerProfile

    layer = {"backbone_rxn": "r_1", "chain_rxn": "r_2", "merge_rxn": "r_3",
             "backbone_exchange": "r_4", "chain_exchange": "r_5", "backbone_met": "s_1",
             "chain_met": "s_2", "lipid_met": "s_3"}
    profile = UnslimerProfile(
        slime_layer=layer, excluded_classes=["ceramide"],
        chain_names={"16:0": ("palmitate", ("palmitoyl-CoA",))},
        lookup_classes={"ergosterol ester": "ergosteryl {fatty_acid}"},
        merge_names={"merged": {"a (1)", "a (2)"}})
    path = tmp_path / "config.yml"
    path.write_text("lipids:\n  tables: lipids/\nother: 1\n", encoding="utf-8")
    write_profile(profile, path)
    first = path.read_text(encoding="utf-8")
    write_profile(profile, path)
    assert path.read_text(encoding="utf-8") == first
    assert first.startswith("lipids:\n  tables: lipids/\nother: 1\n")
    assert 'label: "16:0"' in first
    assert read_profile(path) == profile


@needs_model
def test_rows_are_matched_to_expansions_by_participants_not_by_row_order(converted):
    """The order of the rows of reactions.tsv does not change which expansion gets which row."""
    import copy
    import random

    from raven_toolbox.lipids import slimer

    _, _, pooled, config, _ = converted

    def built(cfg):
        model = pooled.copy()
        slimer(model, cfg, log=lambda *_: None)
        return {r.id: (r.name, r.gene_reaction_rule, r.notes.get("note", ""),
                       tuple(sorted((m.id, round(c, 9)) for m, c in r.metabolites.items())))
                for r in model.reactions}

    reference = built(config)
    shuffled = copy.deepcopy(config)
    random.Random(7).shuffle(shuffled.reactions)
    assert built(shuffled) == reference

    # rows without participants are given out in the order of the table, as before
    for row in shuffled.reactions:
        row.participants = ""
    assert built(shuffled) != reference


@needs_model
def test_unslimer_reads_the_names_that_slimer_generates(converted):
    """An expansion without a row is named with its chains; converting it back works."""
    import copy
    from collections import Counter

    from raven_toolbox.lipids import slimer, unslimer

    _, _, pooled, config, _ = converted
    count = Counter(r.parent_rxn for r in config.reactions)
    without = copy.deepcopy(config)
    dropped = [r for r in without.reactions if count[r.parent_rxn] == 1][:3]
    without.reactions = [r for r in without.reactions if r not in dropped]
    model = pooled.copy()
    slimer(model, without, log=lambda *_: None)
    assert any(r.id.startswith("slr_") for r in model.reactions)
    unslimer(model, read_profile(CONFIG_YML), log=lambda *_: None)
    assert len(model.reactions) == len(pooled.reactions)


@needs_model
def test_first_mode_without_exceptions_gives_every_expansion_a_unique_id(converted):
    """Expansions that share a chain key are told apart by their participants, not by row order."""
    import copy
    import random

    from raven_toolbox.lipids import slimer

    _, _, pooled, config, _ = converted
    bare = copy.deepcopy(config)
    bare.exceptions = []

    def built(cfg):
        model = pooled.copy()
        slimer(model, cfg, ambiguity="first", log=lambda *_: None)
        return {r.id: tuple(sorted((m.id, round(c, 9)) for m, c in r.metabolites.items()))
                for r in model.reactions}

    reference = built(bare)
    shuffled = copy.deepcopy(bare)
    random.Random(3).shuffle(shuffled.reactions)
    assert built(shuffled) == reference


@needs_model
def test_unslimer_reuses_the_class_metabolites_that_skipped_reactions_keep(converted):
    """A reaction that slimer skips keeps its pooled class and pool metabolites; unslimer adds no copies."""
    import copy

    from raven_toolbox.lipids import slimer, unslimer
    from raven_toolbox.lipids.config import ExceptionRow

    _, _, pooled, config, _ = converted
    skipped = copy.deepcopy(config)
    parents = sorted({r.parent_rxn for r in skipped.reactions})
    for parent in ("r_3160", "r_3372", "r_3845", "r_0127"):
        assert parent in parents
        skipped.exceptions.append(ExceptionRow(parent_rxn=parent, action="skip"))
    model = pooled.copy()
    slimer(model, skipped, log=lambda *_: None)
    unslimer(model, read_profile(CONFIG_YML), log=lambda *_: None)
    assert len(model.metabolites) == len(pooled.metabolites)
    assert len(model.reactions) == len(pooled.reactions)

    def by_name(rxn):
        return sorted((m.name, m.compartment, round(c, 6)) for m, c in rxn.metabolites.items())

    assert all(by_name(r) == by_name(model.reactions.get_by_id(r.id)) for r in pooled.reactions)


@needs_model
def test_slimer_warns_when_the_chain_and_class_abundances_disagree(converted):
    """The chain abundances must supply the chains that the class abundances need."""
    import copy
    import warnings

    from raven_toolbox.lipids import chain_balance, slimer

    _, _, pooled, config, _ = converted
    supply, demand = chain_balance(config, "REF")
    assert abs(supply / demand - 1) < 0.005
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        slimer(pooled.copy(), config, log=lambda *_: None)

    off = copy.deepcopy(config)
    for values in off.chain_abundance.values():
        values["REF"] *= 1.02
    with pytest.warns(UserWarning, match="chain abundances of 'REF' supply"):
        slimer(pooled.copy(), off, log=lambda *_: None)


@needs_model
def test_balance_chain_abundance_scales_the_chains_to_the_classes(converted):
    """The chain distribution stays as it is; only the total changes, until supply equals need."""
    import copy
    import warnings

    from raven_toolbox.lipids import balance_chain_abundance, chain_balance, slimer
    from raven_toolbox.lipids.composition import chain_fractions

    _, _, pooled, config, _ = converted
    off = copy.deepcopy(config)
    for values in off.chain_abundance.values():
        values["REF"] *= 1.02
    before = chain_fractions(off, "REF")
    factor = balance_chain_abundance(off, "REF")
    supply, demand = chain_balance(off, "REF")
    assert abs(supply / demand - 1) < 1e-12
    assert 0.97 < factor < 0.99
    after = chain_fractions(off, "REF")
    assert all(abs(after[k] - before[k]) < 1e-12 for k in before)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        slimer(pooled.copy(), off, log=lambda *_: None)
    model = pooled.copy()
    slimer(model, off, log=lambda *_: None)
    assert model.slim_optimize() > 0.05


def test_abundances_given_as_numpy_numbers_are_read_back(tmp_path):
    config = LipidConfig()
    config.class_abundance = {"PC": {"REF": np.float64(0.5)}}
    write_config(config, tmp_path / "config.yml")
    assert read_config(tmp_path / "config.yml").class_abundance == {"PC": {"REF": 0.5}}


@pytest.mark.parametrize("options, condition, ambiguity", [
    (["--condition", "O400"], "O400", "strict"),
    (["--condition=O400", "--first-match"], "O400", "first"),
    ([], None, "strict"),
])
def test_command_line_options_of_expand(monkeypatch, tmp_path, options, condition, ambiguity):
    from raven_toolbox.lipids import expand

    calls = []
    monkeypatch.setattr("raven_toolbox.io.read_yaml_model", lambda path: "model")
    monkeypatch.setattr("raven_toolbox.io.write_yaml_model", lambda model, path: None)
    monkeypatch.setattr(expand, "read_config", lambda path: "config")
    monkeypatch.setattr(expand, "slimer", lambda *a, **k: calls.append((a, k)))
    expand.main(["expand", "in.yml", str(tmp_path / "out.yml"), "config.yml", *options])
    assert calls == [(("model", "config", condition), {"ambiguity": ambiguity})]


def test_a_chain_with_abundance_zero_returns_in_another_condition():
    import copy

    from raven_toolbox.lipids.composition import set_lipid_composition
    from raven_toolbox.lipids.expand import slimer

    model, config = _toy()
    config.chain_abundance = {"16:0": {"REF": 0.5, "NO16": 0.0}, "18:1": {"REF": 0.5, "NO16": 1.0}}
    pool = model.reactions.r_0001
    set_lipid_composition(model, config, "REF")
    before = {m.id: c for m, c in pool.metabolites.items()}
    set_lipid_composition(model, config, "NO16")
    assert {m.id: c for m, c in pool.metabolites.items()} == {"s_0007": -1, "s_0004": 1}
    # the SLIME model is expanded over both chains, although one has no coefficient in the pool
    slime = slimer(model.copy(), copy.deepcopy(config), "REF", log=lambda *_: None)
    assert len([r for r in slime.reactions if r.id.startswith("slr_") or r.id == "r_0002"]) == 4
    set_lipid_composition(model, config, "REF")
    assert {m.id: c for m, c in pool.metabolites.items()} == pytest.approx(before)


def test_a_metabolite_that_the_config_does_not_name_is_an_error():
    from raven_toolbox.lipids.composition import CompositionError, set_lipid_composition

    model, config = _toy()
    config.chains[0].acyl_coa = []
    with pytest.raises(CompositionError, match="s_0006"):
        set_lipid_composition(model, config, "REF")


def test_chain_balance_counts_the_chains_and_not_the_positions():
    """Monolysocardiolipin has four positions and three chains."""
    from raven_toolbox.lipids import chain_balance
    from raven_toolbox.lipids.species import Chain

    chains = [Chain("16:0", "C16H32O2")]
    config = LipidConfig(chains=chains, chain_abundance={"16:0": {"REF": 0.1}},
                         classes=[LipidClass("MLCL", 4, "positional", "C12H19O16P2R3", biomass_met="s_1")])
    mass = F.mass(F.parse(F.to_specific("C12H19O16P2R3", ["16:0"] * 3))) / 1000
    config.class_abundance = {"MLCL": {"REF": mass}}
    assert chain_balance(config, "REF")[1] == pytest.approx(3.0)


def test_a_count_with_a_decimal_point_is_read_as_a_whole_number(tmp_path):
    """A spreadsheet can write the number of acyl positions as 2.0."""
    config = LipidConfig()
    config.classes.append(LipidClass("PC", positions=2, name_style="", formula=""))
    write_config(config, tmp_path / "config.yml")
    table = next(tmp_path.rglob("classes.tsv"))
    lines = [line.split("\t") for line in table.read_text().splitlines()]
    lines[1][lines[0].index("positions")] = "2.0"
    table.write_text("\n".join("\t".join(line) for line in lines) + "\n")
    assert [c.positions for c in read_config(tmp_path / "config.yml").classes] == [2]
