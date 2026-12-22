"""Tests for add_reactions_from_model (addRxnsGenesMets port)."""
import cobra
import pytest

from raven_toolbox.manipulation import add_reactions_from_equations, add_reactions_from_model


@pytest.fixture
def draft():
    m = cobra.Model("draft")
    m.add_metabolites(
        [cobra.Metabolite("glc_c", name="Glucose", formula="C6H12O6", compartment="c")]
    )
    # an existing reaction so glc_c is in use and we have an id to test skipping
    add_reactions_from_equations(m, [{"id": "R_existing", "equation": "glc_c <=>"}],
        allow_new_mets=True, allow_new_genes=True)
    return m


@pytest.fixture
def source():
    m = cobra.Model("source")
    m.add_metabolites(
        [
            # same name[comp] as draft's glc_c but a DIFFERENT id
            cobra.Metabolite("glucose_c", name="Glucose", formula="C6H12O6", compartment="c"),
            cobra.Metabolite("atp_c", name="ATP", formula="C10H16N5O13P3", charge=-4, compartment="c"),
            cobra.Metabolite("g6p_c", name="G6P", formula="C6H13O9P", compartment="c"),
        ]
    )
    add_reactions_from_equations(
        m,
        [
            {
                "id": "HEX",
                "equation": "glucose_c + atp_c --> g6p_c",
                "name": "hexokinase",
                "bounds": (0, 1000),
                "gene_reaction_rule": "G1",
                "subsystem": "glycolysis",
            },
            {"id": "R_existing", "equation": "glucose_c <=>"},  # id already in draft
        ],
        allow_new_mets=True, allow_new_genes=True,
    )
    return m


def test_metabolite_matched_by_name_comp_not_id(draft, source):
    add_reactions_from_model(draft, source, "HEX")
    hex_rxn = draft.reactions.get_by_id("HEX")
    # Glucose reused from the draft (id glc_c), NOT the source's glucose_c
    assert "glc_c" in {m.id for m in hex_rxn.metabolites}
    assert "glucose_c" not in draft.metabolites


def test_new_metabolites_added_with_metadata(draft, source):
    add_reactions_from_model(draft, source, "HEX")
    assert "atp_c" in draft.metabolites and "g6p_c" in draft.metabolites
    assert draft.metabolites.get_by_id("g6p_c").formula == "C6H13O9P"
    assert draft.metabolites.get_by_id("atp_c").charge == -4


def test_reaction_copied_with_bounds_and_name(draft, source):
    (rxn,) = add_reactions_from_model(draft, source, "HEX")
    assert rxn.id == "HEX"
    assert rxn.name == "hexokinase"
    assert rxn.bounds == (0, 1000)
    assert rxn.subsystem == "glycolysis"
    assert {m.id: rxn.get_coefficient(m.id) for m in rxn.metabolites} == {
        "glc_c": -1.0,
        "atp_c": -1.0,
        "g6p_c": 1.0,
    }


def test_genes_true_copies_gpr_and_creates_genes(draft, source):
    add_reactions_from_model(draft, source, "HEX", genes=True)
    assert draft.reactions.get_by_id("HEX").gene_reaction_rule == "G1"
    assert "G1" in draft.genes


def test_genes_false_no_gpr(draft, source):
    add_reactions_from_model(draft, source, "HEX", genes=False)
    assert draft.reactions.get_by_id("HEX").gene_reaction_rule == ""


def test_genes_string_override(draft, source):
    add_reactions_from_model(draft, source, "HEX", genes="G9 or G10")
    assert draft.reactions.get_by_id("HEX").gene_reaction_rule == "G9 or G10"


def test_skips_already_present(draft, source):
    added = add_reactions_from_model(draft, source, ["HEX", "R_existing"])
    assert [r.id for r in added] == ["HEX"]


def test_all_present_raises(draft, source):
    with pytest.raises(ValueError, match="already in the model"):
        add_reactions_from_model(draft, source, "R_existing")


def test_unknown_source_reaction_raises(draft, source):
    with pytest.raises(ValueError, match="not found in the source model"):
        add_reactions_from_model(draft, source, "NOPE")


def test_note_and_confidence_stored(draft, source):
    (rxn,) = add_reactions_from_model(draft, source, "HEX", note="from KEGG", confidence=2)
    assert rxn.notes["note"] == "from KEGG"
    assert rxn.notes["confidence_score"] == 2


# --- regression: intra-batch met-id minting collision -----------------------

def test_intra_batch_id_minting_unique():
    """Two source mets whose ids both collide with the draft and whose name[comp]
    differs both get routed through new-id minting. Ids minted within the same
    batch are tracked so the two don't collapse to the same generated id."""
    draft = cobra.Model("draft")
    draft.add_metabolites([
        cobra.Metabolite("atp_c", name="ATP-draft", compartment="c"),
        cobra.Metabolite("adp_c", name="ADP-draft", compartment="c"),
    ])
    source = cobra.Model("source")
    source.add_metabolites([
        cobra.Metabolite("atp_c", name="ATP-source", compartment="c"),
        cobra.Metabolite("adp_c", name="ADP-source", compartment="c"),
    ])
    rxn = cobra.Reaction("R1", lower_bound=0, upper_bound=1000)
    source.add_reactions([rxn])
    rxn.add_metabolites({
        source.metabolites.get_by_id("atp_c"): -1,
        source.metabolites.get_by_id("adp_c"): 1,
    })
    add_reactions_from_model(draft, source, "R1")
    # Both source mets minted distinct ids (m1 and m2) — not a collision.
    new_ids = sorted(m.id for m in draft.metabolites if m.id not in ("atp_c", "adp_c"))
    assert len(new_ids) == 2 and len(set(new_ids)) == 2


def test_duplicate_names_resolve_to_the_first_metabolite():
    """The same metabolite is used by the transfer and by an equation with names."""
    model = cobra.Model("d")
    model.add_metabolites([cobra.Metabolite(i, name="x", compartment="c") for i in ("x1", "x2")])
    src = cobra.Model("s")
    src.add_metabolites([cobra.Metabolite("xs", name="x", compartment="c"),
                         cobra.Metabolite("ys", name="y", compartment="c")])
    add_reactions_from_equations(src, [{"id": "S1", "equation": "xs --> ys"}],
        allow_new_mets=True, allow_new_genes=True)
    add_reactions_from_model(model, src, ["S1"])
    add_reactions_from_equations(model, [{"id": "E1", "equation": "x[c] --> y[c]"}], mets_by="name",
        allow_new_mets=True, allow_new_genes=True)
    assert model.reactions.S1.metabolites == model.reactions.E1.metabolites
    assert "x1" in {m.id for m in model.reactions.S1.metabolites}


def test_coefficients_of_source_metabolites_with_one_name_are_summed(draft):
    src = cobra.Model("s")
    src.add_metabolites([cobra.Metabolite(i, name="Glucose", compartment="c") for i in ("g1", "g2")])
    add_reactions_from_equations(src, [{"id": "S1", "equation": "g1 + 2 g2 --> "}],
        allow_new_mets=True, allow_new_genes=True)
    add_reactions_from_model(draft, src, ["S1"])
    assert {m.id: c for m, c in draft.reactions.S1.metabolites.items()} == {"glc_c": -3}


def test_metabolites_without_a_name_are_matched_by_id():
    """cobra gives a metabolite an empty name unless one is set."""
    model, src = cobra.Model("d"), cobra.Model("s")
    model.add_metabolites([cobra.Metabolite(i, compartment="c") for i in ("a_c", "b_c")])
    src.add_metabolites([cobra.Metabolite(i, compartment="c") for i in ("b_c", "d_c")])
    r = cobra.Reaction("S1")
    src.add_reactions([r])
    r.add_metabolites({"b_c": -1, "d_c": 1})
    add_reactions_from_model(model, src, ["S1"])
    assert {m.id: c for m, c in model.reactions.S1.metabolites.items()} == {"b_c": -1, "d_c": 1}
