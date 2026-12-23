"""Tests for raven_toolbox.annotation (SBO terms + ΔG CSV persistence)."""
from __future__ import annotations

import math

import cobra
import pandas as pd

from raven_toolbox.annotation import (
    DEFAULT_BIOMASS_MET_NAMES,
    add_sbo_terms,
    load_delta_g,
    save_delta_g,
)
from raven_toolbox.annotation.sbo import _default_transport_detector

# --- shared tiny model -------------------------------------------------

def _toy_model() -> cobra.Model:
    """Toy yeast-flavoured model with: extracellular exchange, transport,
    metabolic, biomass, NGAM, generic pseudo, lipid-backbone biomass met."""
    m = cobra.Model("toy")
    m.compartments = {"c": "cytoplasm", "e": "extracellular", "x": "peroxisome"}

    mets = {
        "atp_c":      cobra.Metabolite("atp_c",      name="ATP",      compartment="c", charge=-4, formula="C10H12N5O13P3"),
        "atp_x":      cobra.Metabolite("atp_x",      name="ATP",      compartment="x", charge=-4, formula="C10H12N5O13P3"),
        "glc_e":      cobra.Metabolite("glc_e",      name="glucose",  compartment="e", charge=0,  formula="C6H12O6"),
        "biomass":    cobra.Metabolite("biomass_c",  name="biomass",  compartment="c"),
        "lipid_bb":   cobra.Metabolite("lbb_c",      name="lipid backbone", compartment="c"),
    }
    m.add_metabolites(list(mets.values()))

    # Exchange (single met in extracellular)
    ex = cobra.Reaction("EX_glc", lower_bound=-10, upper_bound=1000)
    ex.add_metabolites({mets["glc_e"]: -1})
    # Transport (ATP_c ↔ ATP_x — same met name, two compartments)
    tr = cobra.Reaction("ATP_tx", lower_bound=-1000, upper_bound=1000)
    tr.add_metabolites({mets["atp_c"]: -1, mets["atp_x"]: 1})
    # Normal metabolic reaction
    met = cobra.Reaction("metab1", lower_bound=0, upper_bound=1000)
    met.add_metabolites({mets["glc_e"]: -1, mets["atp_c"]: 1})
    # Biomass pseudoreaction (must be last for the bug-compat test)
    bio = cobra.Reaction("biomass_rxn", lower_bound=0, upper_bound=1000)
    bio.name = "biomass pseudoreaction"
    bio.add_metabolites({mets["atp_c"]: -1, mets["biomass"]: 1})
    m.add_reactions([ex, tr, met, bio])
    return m


# --- add_sbo_terms -----------------------------------------------------

def _toy_model_with_genes() -> cobra.Model:
    m = _toy_model()
    m.reactions.get_by_id("metab1").gene_reaction_rule = "g1 or g2"
    return m


def test_genes_get_gene_sbo():
    m = _toy_model_with_genes()
    add_sbo_terms(m)
    assert [g.annotation["sbo"] for g in m.genes] == ["SBO:0000243", "SBO:0000243"]


def test_existing_gene_sbo_is_kept():
    m = _toy_model_with_genes()
    m.genes.get_by_id("g1").annotation["sbo"] = "SBO:0000000"
    add_sbo_terms(m)
    assert m.genes.get_by_id("g1").annotation["sbo"] == "SBO:0000000"
    assert m.genes.get_by_id("g2").annotation["sbo"] == "SBO:0000243"


def test_genes_can_be_left_alone():
    m = _toy_model_with_genes()
    add_sbo_terms(m, assign_genes=False)
    assert all("sbo" not in g.annotation for g in m.genes)


def test_default_biomass_names_set_is_reasonable():
    assert {"biomass", "DNA", "RNA", "protein", "lipid"} <= DEFAULT_BIOMASS_MET_NAMES


def test_simple_chemical_gets_simple_sbo():
    m = _toy_model()
    add_sbo_terms(m)
    assert m.metabolites.get_by_id("glc_e").annotation["sbo"] == "SBO:0000247"


def test_biomass_pseudo_metabolite_gets_biomass_sbo():
    m = _toy_model()
    add_sbo_terms(m)
    assert m.metabolites.get_by_id("biomass_c").annotation["sbo"] == "SBO:0000649"


def test_lipid_backbone_suffix_match():
    m = _toy_model()
    add_sbo_terms(m)
    assert m.metabolites.get_by_id("lbb_c").annotation["sbo"] == "SBO:0000649"


def test_exchange_gets_exchange_sbo():
    m = _toy_model()
    add_sbo_terms(m)
    assert m.reactions.get_by_id("EX_glc").annotation["sbo"] == "SBO:0000627"


def test_transport_gets_transport_sbo():
    m = _toy_model()
    add_sbo_terms(m)
    assert m.reactions.get_by_id("ATP_tx").annotation["sbo"] == "SBO:0000655"


def test_biomass_pseudoreaction_gets_pseudo_sbo_by_default():
    m = _toy_model()
    add_sbo_terms(m)
    assert m.reactions.get_by_id("biomass_rxn").annotation["sbo"] == "SBO:0000629"


def test_fill_semantic_preserves_existing():
    m = _toy_model()
    rxn = m.reactions.get_by_id("metab1")
    rxn.annotation["sbo"] = "SBO:0009999"
    add_sbo_terms(m)
    assert rxn.annotation["sbo"] == "SBO:0009999"


def test_custom_transport_detector_overrides_default():
    m = _toy_model()
    add_sbo_terms(m, transport_detector=lambda _m: set())
    # ATP_tx is no longer flagged transport → falls through to default
    # (it has 2 metabolites so it is not exchange/sink/demand).
    assert m.reactions.get_by_id("ATP_tx").annotation["sbo"] == "SBO:0000176"


def test_default_transport_detector_finds_transport():
    m = _toy_model()
    transports = _default_transport_detector(m)
    assert "ATP_tx" in transports
    assert "EX_glc" not in transports


# --- ΔG CSV round-trip ------------------------------------------------

def test_save_then_load_round_trip(tmp_path):
    m = _toy_model()
    m.metabolites.get_by_id("atp_c").notes["deltaG"] = "-12.34"
    m.metabolites.get_by_id("glc_e").notes["deltaG"] = "0.5"

    csv = tmp_path / "met_dg.csv"
    written = save_delta_g(m.metabolites, csv)
    assert written == len(m.metabolites)
    df = pd.read_csv(csv)
    assert list(df.columns) == ["id", "deltaG"]

    # Reload on a fresh model
    fresh = _toy_model()
    stamped = load_delta_g(fresh.metabolites, csv)
    assert stamped == 2
    assert fresh.metabolites.get_by_id("atp_c").notes["deltaG"] == "-12.34"
    assert fresh.metabolites.get_by_id("glc_e").notes["deltaG"] == "0.5"


def test_save_writes_nan_for_missing_notes(tmp_path):
    m = _toy_model()  # no notes set
    csv = tmp_path / "met_dg.csv"
    save_delta_g(m.metabolites, csv)
    df = pd.read_csv(csv)
    assert len(df) == len(m.metabolites)
    assert df["deltaG"].apply(lambda v: math.isnan(v)).all()


def test_load_skips_nan_rows(tmp_path):
    """A NaN in the CSV must NOT clobber the entity's existing note."""
    m = _toy_model()
    m.metabolites.get_by_id("atp_c").notes["deltaG"] = "preserved"

    csv = tmp_path / "met_dg.csv"
    pd.DataFrame(
        {"Var1": ["atp_c", "glc_e"], "Var2": [math.nan, 1.0]}
    ).to_csv(csv, index=False)

    load_delta_g(m.metabolites, csv)
    assert m.metabolites.get_by_id("atp_c").notes["deltaG"] == "preserved"
    assert m.metabolites.get_by_id("glc_e").notes["deltaG"] == "1.0"


def test_load_stores_the_missing_sentinel_literally(tmp_path):
    """The ΔG side-car tables write 10000000 for "no valid ΔG", and yeast-GEM's side-car carries it on
    777 of its 4102 reaction rows. load_delta_g does not interpret CSV values, so this is recorded
    like any other matched value -- matching RAVEN's loadDeltaG, which has no sentinel concept at
    all. Callers who need to treat it as absent filter it themselves after loading."""
    m = _toy_model()
    csv = tmp_path / "met_dg.csv"
    pd.DataFrame({"Var1": ["atp_c", "glc_e"], "Var2": [10000000.0, 1.0]}).to_csv(csv, index=False)

    stamped = load_delta_g(m.metabolites, csv)
    assert stamped == 2
    assert m.metabolites.get_by_id("atp_c").notes["deltaG"] == "10000000.0"
    assert m.metabolites.get_by_id("glc_e").notes["deltaG"] == "1.0"


def test_load_reads_ids_that_look_like_numbers_or_missing_values(tmp_path):
    m = cobra.Model("ids")
    m.add_metabolites([cobra.Metabolite(i) for i in ("0012", "3", "NA")])
    path = tmp_path / "met.tsv"
    path.write_text("mets\tdeltaG\n0012\t-1.5\n3\t2\nNA\t4\n")
    assert load_delta_g(m.metabolites, path) == 3
    assert [x.notes["deltaG"] for x in m.metabolites] == ["-1.5", "2.0", "4.0"]


def test_custom_columns_and_note_key(tmp_path):
    m = _toy_model()
    m.metabolites.get_by_id("atp_c").notes["dG_kJ"] = "-30.5"
    csv = tmp_path / "out.csv"
    save_delta_g(
        m.metabolites, csv,
        id_column="id", value_column="dG", note_key="dG_kJ",
    )
    df = pd.read_csv(csv)
    assert list(df.columns) == ["id", "dG"]

    fresh = _toy_model()
    load_delta_g(
        fresh.metabolites, csv,
        id_column="id", value_column="dG", note_key="dG_kJ",
    )
    assert fresh.metabolites.get_by_id("atp_c").notes["dG_kJ"] == "-30.5"


def test_tab_delimited_is_the_default_and_round_trips(tmp_path):
    m = _toy_model()
    m.metabolites.get_by_id("atp_c").notes["deltaG"] = "-12.34"
    m.metabolites.get_by_id("glc_e").notes["deltaG"] = "10000000"
    tsv = tmp_path / "met_dg.tsv"
    save_delta_g(m.metabolites, tsv)
    lines = tsv.read_text().splitlines()
    assert lines[0] == "id\tdeltaG"
    assert lines[1].startswith("atp_c\t-12.34")

    fresh = _toy_model()
    assert load_delta_g(fresh.metabolites, tsv) == 2
    assert fresh.metabolites.get_by_id("atp_c").notes["deltaG"] == "-12.34"
    # Integer-looking values are recorded as floats whatever the other rows hold
    assert fresh.metabolites.get_by_id("glc_e").notes["deltaG"] == "10000000.0"


def test_load_reads_the_first_two_columns_whatever_their_labels(tmp_path):
    m = _toy_model()
    tsv = tmp_path / "met_dg.tsv"
    tsv.write_text("Var1\tVar2\natp_c\t-1.5\n")
    assert load_delta_g(m.metabolites, tsv) == 1
    assert m.metabolites.get_by_id("atp_c").notes["deltaG"] == "-1.5"


def test_explicit_sep_overrides_the_extension(tmp_path):
    m = _toy_model()
    m.metabolites.get_by_id("atp_c").notes["deltaG"] = "2.5"
    path = tmp_path / "met_dg.txt"
    save_delta_g(m.metabolites, path, sep=";")
    assert path.read_text().splitlines()[0] == "id;deltaG"
    fresh = _toy_model()
    assert load_delta_g(fresh.metabolites, path, sep=";") == 1


def test_transport_reactions_need_one_metabolite_in_two_compartments_not_two_without_names():
    m = cobra.Model("m")
    for rxn_id, mets in (("R1", {"a_c": -1, "b_m": 1}), ("R2", {"d_c": -1, "d_m": 1})):
        r = cobra.Reaction(rxn_id)
        m.add_reactions([r])
        r.add_metabolites({cobra.Metabolite(i, compartment=i[-1]): c for i, c in mets.items()})
    add_sbo_terms(m)
    assert m.reactions.R1.annotation["sbo"] == "SBO:0000176"
    assert m.reactions.R2.annotation["sbo"] == "SBO:0000655"
